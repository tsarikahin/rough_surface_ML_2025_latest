from functools import partial
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import uniform
#from sklearn.metrics import root_mean_squared_error, mean_squared_error, mean_absolute_error, r2_score

experiment_path = Path("/home/a11btasa/git_repos/phd_materials/rough_surface_ML_2025/post_processing/moved_models_2/7_kernelridge/basemodel_tuned")

model = joblib.load(experiment_path / "kernel_ridge_tuned.pkl")
model_type = "kernel_ridge"

print(model.get_params())

test_data = pd.read_csv(experiment_path / "scaled_test_features_kernel_ridge_tuned", sep="\t", header=0).values

raw_data = pd.read_csv(experiment_path / "simulation_output_Rough_Surface_Contact_Simulation_run_by_MIRCO_merged.csv", sep="\t", header=0)

bem_time = raw_data["time"].values
leq_zero = bem_time > 0.0

mean_bem_time = np.mean(bem_time)
mean_bem_time_no_zero= np.mean(bem_time[leq_zero])

print(f"The mean evaluation time of the BEM model is: {mean_bem_time} seconds.")

sum_bem_time = np.sum(bem_time)
print(f"The overall cost of database generation is: {sum_bem_time} seconds.")


X_test = test_data[:, :-1]
X_min = np.min(X_test, axis=0)
X_max = np.max(X_test, axis=0)
y_test = test_data[:, -1]
y_test_mean = np.mean(y_test)

t_test_start = time.time()
y_pred_mean = model.predict(X_test)
t_test_end = time.time()
print(f"Testing time (mean): {t_test_end - t_test_start} seconds.")

# rmse = root_mean_squared_error(y_test, y_pred_mean)
# mse = mean_squared_error(y_test, y_pred_mean)
# mae = mean_absolute_error(y_test, y_pred_mean)
# r2 = r2_score(y_test, y_pred_mean)

# nmse = mse / y_test_mean
# nmae = mae / y_test_mean

# print(f"nMSE: {100*nmse} %")
# print(f"NMAE: {100*nmae} %")
# print(f"R2: {r2}")

num_samples = 2000
num_features = X_test.shape[1]

X_pred = np.repeat(np.atleast_2d(X_min), num_samples, axis=0) + np.random.rand(num_samples, num_features)* np.repeat(np.atleast_2d(X_max - X_min), num_samples, axis=0)

def measure_prediction_time(predict):
    t_pred_start = time.time()
    for i in range(num_samples):
        x_pred = X_pred[i, :].reshape(1,-1)
        predict(x_pred)
    t_pred_end = time.time()

    total_pred_time=t_pred_end - t_pred_start
    avg_prediction_time = total_pred_time/num_samples
    print(f"Total time for prediction: {total_pred_time}.")
    print(f"Avg prediction time per sample: {avg_prediction_time}.")
    return total_pred_time, avg_prediction_time

print("Predicting:")
total_prediction_time, avg_prediction_time = measure_prediction_time(model.predict)

training_time = 9.18 # seconds
hyperparameter_optimization_time = 2599 # seconds

max_exponent = 9
number_of_simulations = np.logspace(0, max_exponent, 1000)
evaluation_time_surrogate = avg_prediction_time * number_of_simulations
evaluation_time_bem = mean_bem_time * number_of_simulations
eval_train_time = evaluation_time_surrogate + training_time
eval_train_hyper_time = eval_train_time + hyperparameter_optimization_time
eval_train_hyper_data_time = eval_train_hyper_time + sum_bem_time

def break_even_point(t_overhead, t_pred_bem, t_pred_krr):
    return np.ceil(t_overhead/(t_pred_bem - t_pred_krr))

print(f"Break even for hyper+train: {break_even_point(training_time+hyperparameter_optimization_time, mean_bem_time,avg_prediction_time)}")
print(f"Break even for data+hyper+train: {break_even_point(sum_bem_time+training_time+hyperparameter_optimization_time, mean_bem_time,avg_prediction_time)}")

krr_colour="blue"
bem_colour="orange"
linewidth=2

plt.figure(figsize=(8, 8))
plt.loglog(number_of_simulations, evaluation_time_surrogate, color="black", linestyle="--",  linewidth=linewidth,label=r"$t_p$")
plt.loglog(number_of_simulations, eval_train_time, color="green", linestyle="--", linewidth=linewidth,label=r"$t_p + t_f$")
plt.loglog(number_of_simulations, eval_train_hyper_time, color="purple", linestyle="--",  linewidth=linewidth,label=r"$t_p + t_f + t_h$")
plt.loglog(number_of_simulations, eval_train_hyper_data_time, color=krr_colour, linestyle="-",  linewidth=linewidth, label=r"$KRR = t_p + t_f + t_h + t_d$")
plt.loglog(number_of_simulations, evaluation_time_bem, color=bem_colour, linestyle="-", linewidth=linewidth, label=r"$BEM$")

# Add labels, legend, and grid
plt.xlabel('Number of simulations')
plt.ylabel('Time (s)')
plt.xticks(10.0**np.arange(0,max_exponent+1))
plt.yticks(10.0**np.arange(-3,11))
plt.legend(loc="lower right")
plt.grid(True, which="both", ls="--")
plt.tight_layout()

plt.savefig("comparative_cost_analysis.png", dpi=300)
plt.show()


