import streamlit as st
import pandas as pd
import pulp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# --------------- 原核心函数（保持不变） ---------------
def compute_irr(cashflows, guess=0.1, max_iter=1000, tol=1e-6):
    def npv(rate):
        return sum(cf / ((1 + rate) ** i) for i, cf in enumerate(cashflows))
    rate = guess
    for _ in range(max_iter):
        npv_val = npv(rate)
        if abs(npv_val) < tol:
            return rate
        deriv = sum(-i * cf / ((1 + rate) ** (i + 1)) for i, cf in enumerate(cashflows))
        if deriv == 0:
            break
        new_rate = rate - npv_val / deriv
        if abs(new_rate - rate) < tol:
            return new_rate
        rate = new_rate
    return np.nan


def optimize_for_n(n, df, params):
    Pmax = n * params['power']
    Emax = n * params['capacity']
    eta = params['efficiency']
    SOC_min_kWh = params['soc_min'] * Emax
    SOC_max_kWh = params['soc_max'] * Emax
    SOC_init_kWh = params['soc_init'] * Emax

    total_profit = 0.0
    total_charge = 0.0
    total_discharge = 0.0
    total_charge_cost = 0.0
    total_discharge_revenue = 0.0
    current_soc_init = SOC_init_kWh

    monthly_details = []

    for month in range(1, 13):
        month_data = df[df['month'] == month].copy()
        month_charge = 0.0
        month_discharge = 0.0
        month_charge_cost = 0.0
        month_discharge_revenue = 0.0

        if not month_data.empty:
            T = len(month_data)

            prob = pulp.LpProblem(f"Arbitrage_{month}_n{n}", pulp.LpMaximize)
            p_ch = pulp.LpVariable.dicts("p_ch", range(T), lowBound=0, upBound=Pmax, cat='Continuous')
            p_dis = pulp.LpVariable.dicts("p_dis", range(T), lowBound=0, cat='Continuous')
            u_ch = pulp.LpVariable.dicts("u_ch", range(T), cat='Binary')
            u_dis = pulp.LpVariable.dicts("u_dis", range(T), cat='Binary')
            soc = pulp.LpVariable.dicts("soc", range(T + 1), lowBound=SOC_min_kWh, upBound=SOC_max_kWh, cat='Continuous')

            profit_expr = pulp.lpSum(
                p_dis[t] * month_data.iloc[t]['market_price'] - p_ch[t] * month_data.iloc[t]['market_price']
                for t in range(T)
            )
            prob += profit_expr

            for t in range(T):
                prob += u_ch[t] + u_dis[t] <= 1
                prob += p_ch[t] <= Pmax * u_ch[t]
                prob += p_dis[t] <= (eta * Pmax) * u_dis[t]
                prob += p_dis[t] <= month_data.iloc[t]['load_kw']

            prob += soc[0] == current_soc_init
            for t in range(T):
                prob += soc[t + 1] == soc[t] + p_ch[t] - p_dis[t] * (1.0 / eta)

            prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=300))

            if prob.status == pulp.LpStatusOptimal:
                p_ch_vals = [p_ch[t].varValue if p_ch[t].varValue >= 1 else 0 for t in range(T)]
                p_dis_vals = [p_dis[t].varValue if p_dis[t].varValue >= 1 else 0 for t in range(T)]

                soc_vals = [current_soc_init]
                for t in range(T):
                    new_soc = soc_vals[-1] + p_ch_vals[t] - p_dis_vals[t] / eta
                    new_soc = max(SOC_min_kWh, min(SOC_max_kWh, new_soc))
                    soc_vals.append(new_soc)

                month_charge = sum(p_ch_vals)
                month_discharge = sum(p_dis_vals)
                month_charge_cost = sum(p_ch_vals[t] * month_data.iloc[t]['market_price'] for t in range(T))
                month_discharge_revenue = sum(p_dis_vals[t] * month_data.iloc[t]['market_price'] for t in range(T))

                current_soc_init = soc_vals[-1]
            else:
                st.warning(f"{month}月未找到最优解，按零收益处理。")

        monthly_details.append({
            '月份': month,
            '充电量(kWh)': month_charge,
            '放电量(kWh)': month_discharge,
            '充电成本(元)': month_charge_cost,
            '放电收入(元)': month_discharge_revenue,
            '套利利润(元)': month_discharge_revenue - month_charge_cost,
        })

        total_charge += month_charge
        total_discharge += month_discharge
        total_charge_cost += month_charge_cost
        total_discharge_revenue += month_discharge_revenue
        total_profit += (month_discharge_revenue - month_charge_cost)

    return total_profit, total_charge, total_discharge, total_charge_cost, total_discharge_revenue, monthly_details


def load_data_from_df(df_price_raw, df_load_raw):
    # 原始价格处理
    df_price = df_price_raw.copy()
    df_price.columns = df_price.columns.str.strip()
    if '节点名称' in df_price.columns:
        df_price = df_price[df_price['节点名称'] == '均值'].copy()
        df_price.drop(columns=['节点名称'], inplace=True)
    if '单位' in df_price.columns:
        df_price.drop(columns=['单位'], inplace=True)

    hour_cols = [f'{h:02d}:00' for h in range(24)]
    # 统一列名
    rename_map = {}
    for col in df_price.columns:
        if ':' in col:
            hour_part = col.split(':')[0]
            if hour_part.isdigit():
                h = int(hour_part)
                if 0 <= h <= 23:
                    rename_map[col] = f'{h:02d}:00'
    df_price.rename(columns=rename_map, inplace=True)

    raw_prices = []
    for _, row in df_price.iterrows():
        date_str = row['日期']
        if pd.isna(date_str):
            continue
        date = pd.to_datetime(date_str)
        for h in range(24):
            price_mwh = row.get(hour_cols[h], 0)
            if pd.isna(price_mwh):
                price_mwh = 0
            raw_prices.append({
                'datetime': date + pd.Timedelta(hours=h),
                'market_price': price_mwh / 1000.0
            })
    df_raw_price_ts = pd.DataFrame(raw_prices).set_index('datetime').sort_index()

    # 原始负荷处理
    df_load = df_load_raw.copy()
    df_load.columns = df_load.columns.str.strip()
    if '节点名称' in df_load.columns:
        df_load.drop(columns=['节点名称'], inplace=True)
    if '单位' in df_load.columns:
        df_load.drop(columns=['单位'], inplace=True)

    rename_map = {}
    for col in df_load.columns:
        if ':' in col:
            hour_part = col.split(':')[0]
            if hour_part.isdigit():
                h = int(hour_part)
                if 0 <= h <= 23:
                    rename_map[col] = f'{h:02d}:00'
    df_load.rename(columns=rename_map, inplace=True)

    raw_load = []
    for _, row in df_load.iterrows():
        date_str = row['日期']
        if pd.isna(date_str):
            continue
        date = pd.to_datetime(date_str)
        for h in range(24):
            load_val = row.get(hour_cols[h], 0)
            if pd.isna(load_val):
                load_val = 0
            raw_load.append({
                'datetime': date + pd.Timedelta(hours=h),
                'load_kw': load_val
            })
    df_raw_load_ts = pd.DataFrame(raw_load).set_index('datetime').sort_index()

    common_idx = df_raw_price_ts.index.intersection(df_raw_load_ts.index)
    if len(common_idx) == 0:
        return None
    df = pd.DataFrame(index=common_idx)
    df['market_price'] = df_raw_price_ts.loc[common_idx, 'market_price']
    df['load_kw'] = df_raw_load_ts.loc[common_idx, 'load_kw']
    df['month'] = df.index.month
    return df


def plot_monthly(monthly_details):
    df_m = pd.DataFrame(monthly_details)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    months = df_m['月份']
    x = range(len(months))
    width = 0.35
    ax1.bar([i - width/2 for i in x], df_m['充电量(kWh)'], width, label='充电量', color='steelblue')
    ax1.bar([i + width/2 for i in x], df_m['放电量(kWh)'], width, label='放电量', color='orange')
    ax1.set_ylabel('电量 (kWh)')
    ax1.set_title('月度充放电量')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{m}月' for m in months])
    ax1.legend()
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    ax2.plot(months, df_m['套利利润(元)'], marker='o', linewidth=2, color='green')
    ax2.set_xlabel('月份')
    ax2.set_ylabel('利润 (元)')
    ax2.set_title('月度套利利润')
    ax2.set_xticks(months)
    ax2.set_xticklabels([f'{m}月' for m in months])
    ax2.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    return fig


# --------------- Streamlit 界面 ---------------
st.set_page_config(page_title="储能套利经济性评估", layout="wide")
st.title("⚡ 储能套利经济性评估工具")

with st.sidebar:
    st.header("📁 数据上传")
    price_file = st.file_uploader("电价 Excel 文件", type=["xlsx"], key="price")
    load_file = st.file_uploader("负荷 Excel 文件", type=["xlsx"], key="load")

    st.header("🔧 储能参数")
    power = st.number_input("单台额定功率 (kW)", value=125.0, step=1.0)
    capacity = st.number_input("单台额定容量 (kWh)", value=265.0, step=1.0)
    efficiency = st.number_input("充放电效率", value=0.9, step=0.01, min_value=0.0, max_value=1.0)
    soc_min = st.number_input("最小 SOC 比例", value=0.05, step=0.01)
    soc_max = st.number_input("最大 SOC 比例", value=0.95, step=0.01)
    soc_init = st.number_input("初始 SOC 比例", value=0.5, step=0.01)

    st.header("💰 财务参数")
    equipment_cost = st.number_input("初始设备成本 (元/kWh)", value=650)
    engineering_cost = st.number_input("初始工程成本 (元/kWh)", value=110)
    intermediary_fee = st.number_input("居间费用 (元/kWh)", value=0)
    maintenance_fee = st.number_input("设备维护费 (元/kWh/年)", value=20)
    insurance_fee = st.number_input("设备保险费 (元/kWh/年)", value=10)
    project_life = st.number_input("项目寿命 (年)", value=15)

    units_option = st.radio("储能台数设置", ["自动寻优（推荐）", "手动指定"])
    if units_option == "手动指定":
        units = st.number_input("台数", min_value=1, value=1)
    else:
        units = None

    start_btn = st.button("开始计算", type="primary")

if start_btn:
    if price_file is None or load_file is None:
        st.error("请先上传电价和负荷文件！")
    else:
        with st.spinner("正在加载数据..."):
            try:
                df_price = pd.read_excel(price_file, sheet_name=0, header=0)
                df_load = pd.read_excel(load_file, sheet_name='数据格式', header=0)
                df = load_data_from_df(df_price, df_load)
                if df is None:
                    st.error("电价与负荷数据没有共同时间范围，请检查文件。")
                    st.stop()
            except Exception as e:
                st.error(f"数据读取失败：{e}")
                st.stop()

        max_load = df['load_kw'].max()
        max_n = int(max_load / (efficiency * power))
        if max_n < 1:
            max_n = 1
        st.info(f"负荷峰值：{max_load:.1f} kW，理论最大台数：{max_n}")

        params = {
            'power': power,
            'capacity': capacity,
            'efficiency': efficiency,
            'soc_min': soc_min,
            'soc_max': soc_max,
            'soc_init': soc_init,
        }
        battery_cost_per_kwh = equipment_cost + engineering_cost + intermediary_fee
        single_investment = capacity * battery_cost_per_kwh
        op_cost_per_kwh_year = maintenance_fee + insurance_fee

        if units is not None:
            n_list = [min(units, max_n)]
        else:
            n_list = list(range(1, max_n + 1))

        best_result = None
        best_monthly = None
        progress_bar = st.progress(0)
        for idx, n in enumerate(n_list):
            progress_bar.progress((idx + 1) / len(n_list))
            profit, charge, discharge, charge_cost, discharge_rev, monthly_details = optimize_for_n(n, df, params)

            investment = n * single_investment
            annual_op = op_cost_per_kwh_year * n * capacity
            net_profit = profit - annual_op

            if net_profit <= 0:
                irr = -1.0
                payback = float('inf')
            else:
                payback = investment / net_profit
                cf = [-investment] + [net_profit] * project_life
                irr = compute_irr(cf)

            if best_result is None or irr > best_result[10] or (irr == best_result[10] and net_profit > best_result[2]):
                best_result = (n, profit, net_profit, annual_op, charge, discharge,
                               charge_cost, discharge_rev, investment, payback, irr)
                best_monthly = monthly_details

        progress_bar.empty()

        if best_result is None:
            st.error("所有方案净收益均≤0，无法回收投资。")
            st.stop()

        n, profit, net_profit, annual_op, charge, discharge, charge_cost, discharge_rev, investment, payback, irr = best_result

        # 结果显示
        st.success("计算完成！")
        col1, col2, col3 = st.columns(3)
        col1.metric("最优储能台数", f"{n} 台")
        col2.metric("总投资", f"{investment:,.0f} 元")
        col3.metric("年净收益", f"{net_profit:,.0f} 元")

        col4, col5, col6 = st.columns(3)
        col4.metric("年充电量", f"{charge:,.0f} kWh")
        col5.metric("年放电量", f"{discharge:,.0f} kWh")
        if charge > 0:
            col6.metric("循环效率", f"{discharge/charge*100:.1f}%")

        col7, col8 = st.columns(2)
        if net_profit > 0:
            col7.metric("回收期", f"{payback:.2f} 年")
            col8.metric("IRR", f"{irr*100:.2f}%")
        else:
            col7.metric("回收期", "无法回收")
            col8.metric("IRR", "负值")

        st.subheader("📅 月度运行明细")
        df_monthly = pd.DataFrame(best_monthly)
        st.dataframe(df_monthly.style.format("{:,.2f}"), use_container_width=True)

        st.subheader("📊 可视化分析")
        fig = plot_monthly(best_monthly)
        st.pyplot(fig)