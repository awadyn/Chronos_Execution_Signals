import pandas as pd  # requires: pip install 'pandas[pyarrow]'
from chronos import Chronos2Pipeline
import sys

pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")

target = sys.argv[1]
pred_period = int(sys.argv[2])
infile = sys.argv[3]

# Load historical target values and past values of covariates
df = pd.read_csv(infile, index_col=0)
length = df.shape[0] 

# need this format for timestamps (do not use log timestamps)
clean_timestamps = pd.date_range(start="2026-01-01", periods=length, freq="1S")

# all or some log columns
cols = ["cycles_sum", "ref_cycles_sum", "instructions_sum", "llc_miss_sum", "joules_sum", "rx_bytes_sum", "tx_bytes_sum"]

# full context data
context_df = df[cols]
context_df["id"] = [0 for i in range(0, length)]
context_df["timestamp"] = clean_timestamps

# historical data before prediction point
context_history_df = context_df.iloc[0:length-pred_period]

# future covariate columns - add/remove from these for ablation test
cov_cols = ["rx_bytes_sum"]
drop_cols = ["cycles_sum", "ref_cycles_sum", "instructions_sum", "llc_miss_sum", "joules_sum", "tx_bytes_sum"]

# (Optional) Load future values of covariates
start = length - pred_period
test_df = context_df.iloc[start:length]
future_df = test_df.drop(columns=drop_cols)

# Generate predictions with covariates
pred_df = pipeline.predict_df(
    context_history_df,
    future_df=future_df,
    prediction_length=pred_period,  # Number of steps to forecast
    quantile_levels=[0.1, 0.5, 0.9],  # Quantile for probabilistic forecast
    id_column="id",  # Column identifying different time series
    timestamp_column="timestamp",  # Column with datetime information
    target=target,  # Column(s) with time series values to predict
)



import matplotlib.pyplot as plt  # requires: pip install matplotlib

cov_cols.extend([target])

ts_context = context_history_df.set_index("timestamp")[cols]
ts_pred = pred_df.set_index("timestamp")
ts_ground_truth = test_df.set_index("timestamp")[cov_cols]

print(ts_context)
print(ts_pred)
print(ts_ground_truth)

cmap = plt.get_cmap('rainbow_r')
colors = [cmap(i / len(cols)) for i in range(len(cols))]
ctr = 0
for col in cols:
    ts_context[col].plot(label=col + " - context", figsize=(12, 3), color=colors[ctr])
    ctr += 1

cmap = plt.get_cmap('gist_gray')
colors = [cmap(i / len(cov_cols)) for i in range(len(cov_cols))]
ctr = 0
for col in cov_cols:
    ts_ground_truth[col].plot(label=col+ " - ground truth", color=colors[ctr])
    ctr += 1

ts_pred["predictions"].plot(label=target + " - forecast", color="xkcd:violet")


plt.fill_between(
    ts_pred.index,
    ts_pred["0.1"],
    ts_pred["0.9"],
    alpha=0.7,
    label="prediction interval",
    color="xkcd:light lavender",
)

plt.legend(loc = "lower left")
plt.title(target + " Prediction")
plt.xlabel("Timestamp")
plt.ylabel(target)
plt.show()
