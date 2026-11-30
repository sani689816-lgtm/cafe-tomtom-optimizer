import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix
from io import BytesIO

st.set_page_config(page_title="카페톰톰 견적 최적화", page_icon="☕", layout="wide")
st.title("☕ 카페톰톰 견적 최적화 프로그램")
st.caption("고객 예산에 맞춰 상품 조합과 수량을 계산하고, 상품 이익 합계가 가장 큰 구성을 찾습니다.")

@st.cache_data
def load_seed():
    return pd.read_csv("상품목록.csv").fillna({"비고": ""})

if "products" not in st.session_state:
    st.session_state.products = load_seed()

with st.sidebar:
    st.header("견적 조건")
    budget = st.number_input("고객 최종 견적 예산 (원)", min_value=1, value=500000, step=10000)
    min_rate = st.slider("예산 사용 최소 비율 (%)", 50, 100, 95)
    shipping = st.number_input("건당 배송·운송비 (원)", min_value=0, value=0, step=5000)
    fee_rate = st.number_input("판매금액 기준 수수료 (%)", min_value=0.0, max_value=30.0, value=0.0, step=0.5)
    st.caption("배송비와 수수료는 판매자 비용으로 계산하며 고객 예산에는 포함하지 않습니다.")

st.subheader("상품 목록")
st.write("판매가격·원가·최소주문수량은 수정할 수 있습니다. 재고 제한은 현재 적용하지 않습니다.")
edited = st.data_editor(
    st.session_state.products,
    use_container_width=True,
    num_rows="dynamic",
    column_config={
        "판매가격(원)": st.column_config.NumberColumn(min_value=1, step=100),
        "매입원가(원)": st.column_config.NumberColumn(min_value=0, step=100),
        "최소주문수량": st.column_config.NumberColumn(min_value=1, step=1),
    },
    key="product_editor"
)
st.session_state.products = edited

uploaded = st.file_uploader("상품목록 CSV 교체하기 (선택)", type=["csv"])
if uploaded is not None:
    try:
        new_df = pd.read_csv(uploaded).fillna("")
        required = ["분류","상품명","단위","판매가격(원)","매입원가(원)","최소주문수량","비고"]
        if all(c in new_df.columns for c in required):
            st.session_state.products = new_df[required]
            st.success("상품목록을 불러왔습니다. 화면이 갱신되면 확인해 주세요.")
        else:
            st.error("CSV 열 이름이 예시 상품목록과 다릅니다.")
    except Exception as e:
        st.error(f"파일을 읽지 못했습니다: {e}")

def optimize(data, budget, min_rate, shipping, fee_rate):
    data = data.copy()
    for c in ["판매가격(원)","매입원가(원)","최소주문수량"]:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.dropna(subset=["상품명","판매가격(원)","매입원가(원)"])
    data = data[(data["판매가격(원)"] > 0) & (data["매입원가(원)"] >= 0)]
    if data.empty:
        return None, "유효한 상품이 없습니다."
    p = data["판매가격(원)"].to_numpy(float)
    c = data["매입원가(원)"].to_numpy(float)
    mins = data["최소주문수량"].fillna(1).clip(lower=1).to_numpy(int)
    n = len(data)
    lo = int(np.ceil(budget * min_rate / 100))
    hi = int(budget)
    ubq = np.floor(hi / p).astype(int)
    if np.any(mins > ubq):
        # 해당 상품은 예산 내 주문 불가하므로 상한 0 처리
        ubq = np.maximum(ubq, 0)
    # variables: q[0:n], z[0:n], y(order)
    N = 2*n + 1
    yidx = 2*n
    objective = np.zeros(N)
    objective[:n] = -(p - c - p*fee_rate/100)
    objective[yidx] = shipping
    integrality = np.ones(N)
    lb = np.zeros(N)
    ub = np.concatenate([ubq.astype(float), np.ones(n), [1.0]])
    # constraints: sales >= lo; sales <= hi; q_i >= min_i*z_i; q_i <= ub_i*z_i; z_i <= y
    A = lil_matrix((2 + 3*n, N), dtype=float)
    lower = np.full(2 + 3*n, -np.inf)
    upper = np.full(2 + 3*n, np.inf)
    A[0, :n] = p
    lower[0] = lo
    A[1, :n] = p
    upper[1] = hi
    for i in range(n):
        r=2+3*i
        A[r, i] = 1
        A[r, n+i] = -mins[i]
        lower[r] = 0
        A[r+1, i] = 1
        A[r+1, n+i] = -ubq[i]
        upper[r+1] = 0
        A[r+2, n+i] = 1
        A[r+2, yidx] = -1
        upper[r+2] = 0
    res = milp(objective, integrality=integrality, bounds=Bounds(lb,ub),
               constraints=LinearConstraint(csr_matrix(A), lower, upper),
               options={"time_limit": 30})
    if res.x is None:
        return None, "조건에 맞는 조합을 찾지 못했습니다. 예산 또는 최소주문 조건을 확인해 주세요."
    q=np.rint(res.x[:n]).astype(int)
    out=data.copy()
    out["추천수량"]=q
    out=out[out["추천수량"]>0].copy()
    if out.empty:
        return None, "예산 조건을 만족하는 상품 조합을 찾지 못했습니다."
    out["판매금액"]=out["판매가격(원)"]*out["추천수량"]
    out["매입금액"]=out["매입원가(원)"]*out["추천수량"]
    out["수수료"]=out["판매금액"]*fee_rate/100
    out["상품이익"]=out["판매금액"]-out["매입금액"]-out["수수료"]
    sales=int(out["판매금액"].sum())
    profit=float(out["상품이익"].sum()-shipping)
    return (out,sales,profit,lo,hi), None

if st.button("최적 견적 계산하기", type="primary", use_container_width=True):
    result, error = optimize(st.session_state.products, budget, min_rate, shipping, fee_rate)
    if error:
        st.error(error)
    else:
        out,sales,profit,lo,hi=result
        st.session_state["last_result"] = (out,sales,profit,lo,hi)

if "last_result" in st.session_state:
    out,sales,profit,lo,hi=st.session_state["last_result"]
    st.divider()
    st.subheader("최적 견적 결과")
    a,b,c,d=st.columns(4)
    a.metric("상품 판매 합계", f"{sales:,.0f}원")
    b.metric("총 예상 이익", f"{profit:,.0f}원")
    c.metric("예산 사용률", f"{sales/budget*100:.1f}%")
    d.metric("예상 이익률", f"{profit/sales*100:.1f}%" if sales else "0%")
    st.dataframe(out[["분류","상품명","추천수량","단위","판매가격(원)","매입원가(원)","판매금액","매입금액","수수료","상품이익"]], use_container_width=True, hide_index=True)
    st.caption(f"상품 판매 합계는 {lo:,.0f}원 이상 {hi:,.0f}원 이하입니다. 총 예상 이익에는 건당 배송·운송비 {shipping:,.0f}원이 차감되어 있습니다.")
    st.warning("현재 계산은 알려주신 상품 원가 기준의 추정치입니다. 재고 제한, 부가세 구분, 인건비·세금·포장 외 추가비용은 아직 반영하지 않았습니다.")
    output=BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        out.to_excel(writer,index=False,sheet_name="최적견적")
    st.download_button("견적 결과 엑셀 다운로드", data=output.getvalue(),
                       file_name="카페톰톰_최적견적.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
else:
    st.info("왼쪽에서 고객 예산과 비용 조건을 입력한 뒤 '최적 견적 계산하기'를 누르세요.")
