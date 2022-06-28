# imagenet prediction using cifar ppuda engine

opt/homebrew/Caskroom/miniforge/base/envs/torch38/bin/python /Users/ecl7037/code/ppuda_experiment/predictml/property_prediction2.py
100%|██████████| 96/96 [00:00<00:00, 1076612.79it/s]
100%|██████████| 49/49 [00:00<00:00, 1644167.17it/s]
p-svr: mae=1111.740/1111.740, mstd=2855.191, n_test_samples=49
p-lr: mae=2164.424/2164.424, mstd=2872.234, n_test_samples=49
p-svr-default: mae=1484.320/1484.320, mstd=3391.081, n_test_samples=49
p-poly2: mae=2101.983/2101.983, mstd=3393.017, n_test_samples=49
p-mlp5: mae=1990.089/1990.089, mstd=3565.061, n_test_samples=49
l-svr: mae=1099.851/1099.851, mstd=2830.438, n_test_samples=49
l-lr: mae=1696.473/1696.473, mstd=1933.709, n_test_samples=49
l-svr-default: mae=1485.477/1485.477, mstd=3390.436, n_test_samples=49
l-poly2: mae=603.707/603.707, mstd=479.801, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=1969.103/1969.103, mstd=3552.072, n_test_samples=49
g-svr: mae=1061.720/1061.720, mstd=2862.850, n_test_samples=49
g-lr: mae=1432.198/1432.198, mstd=1983.790, n_test_samples=49
g-svr-default: mae=1487.012/1487.012, mstd=3394.057, n_test_samples=49
g-poly2: mae=13.629/13.629, mstd=21.073, n_test_samples=49
g-mlp5: mae=1986.261/1986.261, mstd=3564.884, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-svr: mae=1108.568/1108.568, mstd=2832.907, n_test_samples=49
gl-lr: mae=1422.428/1422.428, mstd=1991.622, n_test_samples=49
gl-svr-default: mae=1485.491/1485.491, mstd=3390.442, n_test_samples=49
gl-poly2: mae=286.970/286.970, mstd=752.951, n_test_samples=49
gl-mlp5: mae=1868.759/1868.759, mstd=3489.745, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gp-svr: mae=1110.775/1110.775, mstd=2855.830, n_test_samples=49
gp-lr: mae=2164.424/2164.424, mstd=2872.234, n_test_samples=49
gp-svr-default: mae=1484.380/1484.380, mstd=3391.152, n_test_samples=49
gp-poly2: mae=2101.983/2101.983, mstd=3393.017, n_test_samples=49
gp-mlp5: mae=3525.314/3525.314, mstd=4812.176, n_test_samples=49
glp-svr: mae=1110.567/1110.567, mstd=2855.882, n_test_samples=49
glp-lr: mae=1790.163/1790.163, mstd=2332.369, n_test_samples=49
glp-svr-default: mae=1484.380/1484.380, mstd=3391.152, n_test_samples=49
glp-poly2: mae=1631.914/1631.914, mstd=2430.288, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
glp-mlp5: mae=7530.825/7530.825, mstd=13431.072, n_test_samples=49


# imagenet prediction using imagenet ppuda engine
p-svr: mae=1111.740/1111.740, mstd=2855.191, n_test_samples=49
p-lr: mae=2164.424/2164.424, mstd=2872.234, n_test_samples=49
p-svr-default: mae=1484.320/1484.320, mstd=3391.081, n_test_samples=49
p-poly2: mae=2101.983/2101.983, mstd=3393.017, n_test_samples=49
p-mlp5: mae=1990.089/1990.089, mstd=3565.061, n_test_samples=49
l-svr: mae=1099.851/1099.851, mstd=2830.438, n_test_samples=49
l-lr: mae=1696.473/1696.473, mstd=1933.709, n_test_samples=49
l-svr-default: mae=1485.477/1485.477, mstd=3390.436, n_test_samples=49
l-poly2: mae=603.707/603.707, mstd=479.801, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=1969.103/1969.103, mstd=3552.072, n_test_samples=49
g-svr: mae=1049.069/1049.069, mstd=2781.386, n_test_samples=49
g-lr: mae=1437.361/1437.361, mstd=1978.478, n_test_samples=49
g-svr-default: mae=1486.959/1486.959, mstd=3393.721, n_test_samples=49
g-poly2: mae=15.074/15.074, mstd=21.411, n_test_samples=49
g-mlp5: mae=1985.772/1985.772, mstd=3564.791, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-svr: mae=1109.514/1109.514, mstd=2834.348, n_test_samples=49
gl-lr: mae=1422.465/1422.465, mstd=1991.612, n_test_samples=49
gl-svr-default: mae=1485.491/1485.491, mstd=3390.442, n_test_samples=49
gl-poly2: mae=304.648/304.648, mstd=614.734, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-mlp5: mae=1868.502/1868.502, mstd=3489.688, n_test_samples=49
gp-svr: mae=1111.654/1111.654, mstd=2855.666, n_test_samples=49
gp-lr: mae=2164.424/2164.424, mstd=2872.234, n_test_samples=49
gp-svr-default: mae=1484.380/1484.380, mstd=3391.152, n_test_samples=49
gp-poly2: mae=2101.983/2101.983, mstd=3393.017, n_test_samples=49
gp-mlp5: mae=3525.537/3525.537, mstd=4811.873, n_test_samples=49
glp-svr: mae=1111.457/1111.457, mstd=2855.883, n_test_samples=49
glp-lr: mae=1708.051/1708.051, mstd=2305.366, n_test_samples=49
glp-svr-default: mae=1484.380/1484.380, mstd=3391.152, n_test_samples=49
glp-poly2: mae=1631.961/1631.961, mstd=2430.369, n_test_samples=49
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
glp-mlp5: mae=7530.901/7530.901, mstd=13430.321, n_test_samples=49

# all results - seen (test/train=198/340) + unseen (test/train=33/505)

p-svr: mae=17.221/17.221, mstd=34.167, n_test_samples=198
p-lr: mae=33.671/33.671, mstd=58.868, n_test_samples=198
p-svr-default: mae=28.911/28.911, mstd=64.878, n_test_samples=198
p-poly2: mae=39.071/39.071, mstd=65.462, n_test_samples=198
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
p-mlp5: mae=6882549.971/6882549.971, mstd=8552972.182, n_test_samples=198
l-svr: mae=12.099/12.099, mstd=24.104, n_test_samples=198
l-lr: mae=23.223/23.223, mstd=36.823, n_test_samples=198
l-svr-default: mae=31.372/31.372, mstd=65.122, n_test_samples=198
l-poly2: mae=22.209/22.209, mstd=43.527, n_test_samples=198
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=46.474/46.474, mstd=61.029, n_test_samples=198
g-svr: mae=8.655/8.655, mstd=22.566, n_test_samples=198
g-lr: mae=14.884/14.884, mstd=31.249, n_test_samples=198
g-svr-default: mae=31.963/31.963, mstd=65.845, n_test_samples=198
g-poly2: mae=2.619/2.619, mstd=3.654, n_test_samples=198
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
g-mlp5: mae=39.334/39.334, mstd=70.375, n_test_samples=198
gl-svr: mae=9.721/9.721, mstd=22.800, n_test_samples=198
gl-lr: mae=14.912/14.912, mstd=31.296, n_test_samples=198
gl-svr-default: mae=31.377/31.377, mstd=65.093, n_test_samples=198
gl-poly2: mae=37.590/37.590, mstd=40.070, n_test_samples=198
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-mlp5: mae=33.165/33.165, mstd=61.749, n_test_samples=198
gp-svr: mae=18.791/18.791, mstd=34.433, n_test_samples=198
gp-lr: mae=33.671/33.671, mstd=58.868, n_test_samples=198
gp-svr-default: mae=28.905/28.905, mstd=64.836, n_test_samples=198
gp-poly2: mae=39.071/39.071, mstd=65.462, n_test_samples=198
gp-mlp5: mae=16773.434/16773.434, mstd=20806.659, n_test_samples=198
glp-svr: mae=21.441/21.441, mstd=53.087, n_test_samples=198
glp-lr: mae=29.453/29.453, mstd=59.314, n_test_samples=198
glp-svr-default: mae=28.906/28.906, mstd=64.835, n_test_samples=198
glp-poly2: mae=29.337/29.337, mstd=63.606, n_test_samples=198
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
glp-mlp5: mae=737889.889/737889.889, mstd=917119.172, n_test_samples=198
100%|██████████| 505/505 [00:00<00:00, 3273761.24it/s]
100%|██████████| 33/33 [00:00<00:00, 1488301.42it/s]
p-svr: mae=35.362/35.362, mstd=28.358, n_test_samples=33
p-lr: mae=26.504/26.504, mstd=32.423, n_test_samples=33
p-svr-default: mae=15.890/15.890, mstd=39.052, n_test_samples=33
p-poly2: mae=24.899/24.899, mstd=41.187, n_test_samples=33
p-mlp5: mae=3037.264/3037.264, mstd=41.187, n_test_samples=33
l-svr: mae=66.914/66.914, mstd=18.299, n_test_samples=33
l-lr: mae=10.705/10.705, mstd=7.806, n_test_samples=33
l-svr-default: mae=18.767/18.767, mstd=36.830, n_test_samples=33
l-poly2: mae=9.719/9.719, mstd=2.497, n_test_samples=33
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=16.314/16.314, mstd=40.784, n_test_samples=33
g-svr: mae=26.421/26.421, mstd=22.833, n_test_samples=33
g-lr: mae=66419.108/66419.108, mstd=13.814, n_test_samples=33
g-svr-default: mae=15.672/15.672, mstd=38.123, n_test_samples=33
g-poly2: mae=47123.130/47123.130, mstd=171.497, n_test_samples=33
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
g-mlp5: mae=20.418/20.418, mstd=41.096, n_test_samples=33
gl-svr: mae=65.577/65.577, mstd=18.560, n_test_samples=33
gl-lr: mae=231.108/231.108, mstd=13.733, n_test_samples=33
gl-svr-default: mae=18.803/18.803, mstd=36.806, n_test_samples=33
gl-poly2: mae=211.463/211.463, mstd=9.531, n_test_samples=33
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-mlp5: mae=16.554/16.554, mstd=40.981, n_test_samples=33
gp-svr: mae=44.163/44.163, mstd=25.045, n_test_samples=33
gp-lr: mae=26.504/26.504, mstd=32.423, n_test_samples=33
gp-svr-default: mae=15.899/15.899, mstd=39.043, n_test_samples=33
gp-poly2: mae=24.899/24.899, mstd=41.187, n_test_samples=33
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gp-mlp5: mae=96046.820/96046.820, mstd=41.137, n_test_samples=33
glp-svr: mae=32.569/32.569, mstd=29.603, n_test_samples=33
glp-lr: mae=15.106/15.106, mstd=40.472, n_test_samples=33
glp-svr-default: mae=15.899/15.899, mstd=39.043, n_test_samples=33
glp-poly2: mae=23.768/23.768, mstd=41.187, n_test_samples=33
glp-mlp5: mae=4181.044/4181.044, mstd=41.256, n_test_samples=33
100%|██████████| 514/514 [00:00<00:00, 3545842.53it/s]
100%|██████████| 24/24 [00:00<00:00, 1212810.80it/s]
p-svr: mae=63.869/63.869, mstd=114.307, n_test_samples=24
p-lr: mae=63.023/63.023, mstd=116.961, n_test_samples=24
p-svr-default: mae=64.314/64.314, mstd=121.996, n_test_samples=24
p-poly2: mae=81.922/81.922, mstd=123.968, n_test_samples=24
p-mlp5: mae=707884.109/707884.109, mstd=123.968, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-svr: mae=73.579/73.579, mstd=100.403, n_test_samples=24
l-lr: mae=47.620/47.620, mstd=50.277, n_test_samples=24
l-svr-default: mae=64.062/64.062, mstd=113.916, n_test_samples=24
l-poly2: mae=44.349/44.349, mstd=52.004, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=87.891/87.891, mstd=123.966, n_test_samples=24
g-svr: mae=73.921/73.921, mstd=76.790, n_test_samples=24
g-lr: mae=90478.057/90478.057, mstd=67.585, n_test_samples=24
g-svr-default: mae=64.638/64.638, mstd=122.137, n_test_samples=24
g-poly2: mae=1718.904/1718.904, mstd=505.048, n_test_samples=24
g-mlp5: mae=73.163/73.163, mstd=123.720, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-svr: mae=73.258/73.258, mstd=100.750, n_test_samples=24
gl-lr: mae=194.154/194.154, mstd=42.604, n_test_samples=24
gl-svr-default: mae=64.211/64.211, mstd=113.616, n_test_samples=24
gl-poly2: mae=120.778/120.778, mstd=227.525, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-mlp5: mae=72.938/72.938, mstd=100.981, n_test_samples=24
gp-svr: mae=64.056/64.056, mstd=113.928, n_test_samples=24
gp-lr: mae=63.023/63.023, mstd=116.961, n_test_samples=24
gp-svr-default: mae=64.335/64.335, mstd=122.016, n_test_samples=24
gp-poly2: mae=81.922/81.922, mstd=123.968, n_test_samples=24
gp-mlp5: mae=13429.191/13429.191, mstd=124.041, n_test_samples=24
glp-svr: mae=63.586/63.586, mstd=115.078, n_test_samples=24
glp-lr: mae=69.652/69.652, mstd=105.106, n_test_samples=24
glp-svr-default: mae=64.335/64.335, mstd=122.016, n_test_samples=24
glp-poly2: mae=62.734/62.734, mstd=118.575, n_test_samples=24
glp-mlp5: mae=23182.322/23182.322, mstd=123.841, n_test_samples=24
100%|██████████| 523/523 [00:00<00:00, 3459970.02it/s]
100%|██████████| 15/15 [00:00<00:00, 817072.21it/s]
p-svr: mae=27.445/27.445, mstd=7.966, n_test_samples=15
p-lr: mae=12.101/12.101, mstd=5.630, n_test_samples=15
p-svr-default: mae=6.544/6.544, mstd=7.598, n_test_samples=15
p-poly2: mae=18.660/18.660, mstd=7.966, n_test_samples=15
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
p-mlp5: mae=471089.122/471089.122, mstd=7.966, n_test_samples=15
l-svr: mae=66.025/66.025, mstd=7.966, n_test_samples=15
l-lr: mae=10.720/10.720, mstd=3.203, n_test_samples=15
l-svr-default: mae=7.213/7.213, mstd=3.604, n_test_samples=15
l-poly2: mae=3.918/3.918, mstd=1.931, n_test_samples=15
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=22.538/22.538, mstd=7.959, n_test_samples=15
g-svr: mae=2.673/2.673, mstd=2.513, n_test_samples=15
g-lr: mae=5667.147/5667.147, mstd=3.040, n_test_samples=15
g-svr-default: mae=8.764/8.764, mstd=3.888, n_test_samples=15
g-poly2: mae=706.949/706.949, mstd=2.475, n_test_samples=15
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
g-mlp5: mae=13.329/13.329, mstd=6.266, n_test_samples=15
gl-svr: mae=64.462/64.462, mstd=7.966, n_test_samples=15
gl-lr: mae=7.637/7.637, mstd=3.037, n_test_samples=15
gl-svr-default: mae=7.153/7.153, mstd=3.666, n_test_samples=15
gl-poly2: mae=9.593/9.593, mstd=1.224, n_test_samples=15
gl-mlp5: mae=19.264/19.264, mstd=7.950, n_test_samples=15
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gp-svr: mae=27.985/27.985, mstd=7.966, n_test_samples=15
gp-lr: mae=12.101/12.101, mstd=5.630, n_test_samples=15
gp-svr-default: mae=6.518/6.518, mstd=7.576, n_test_samples=15
gp-poly2: mae=18.660/18.660, mstd=7.966, n_test_samples=15
gp-mlp5: mae=16.475/16.475, mstd=7.983, n_test_samples=15
glp-svr: mae=22.819/22.819, mstd=7.966, n_test_samples=15
glp-lr: mae=12.305/12.305, mstd=5.722, n_test_samples=15
glp-svr-default: mae=6.518/6.518, mstd=7.576, n_test_samples=15
glp-poly2: mae=16.114/16.114, mstd=7.966, n_test_samples=15
glp-mlp5: mae=16.137/16.137, mstd=7.966, n_test_samples=15
100%|██████████| 514/514 [00:00<00:00, 3723440.86it/s]
100%|██████████| 24/24 [00:00<00:00, 1274218.94it/s]
p-svr: mae=37.435/37.435, mstd=36.065, n_test_samples=24
p-lr: mae=29.539/29.539, mstd=42.059, n_test_samples=24
p-svr-default: mae=25.889/25.889, mstd=49.031, n_test_samples=24
p-poly2: mae=34.178/34.178, mstd=50.980, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
p-mlp5: mae=59721.048/59721.048, mstd=50.975, n_test_samples=24
l-svr: mae=11.942/11.942, mstd=17.879, n_test_samples=24
l-lr: mae=10.956/10.956, mstd=10.948, n_test_samples=24
l-svr-default: mae=26.494/26.494, mstd=46.506, n_test_samples=24
l-poly2: mae=11.863/11.863, mstd=8.475, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=34.403/34.403, mstd=50.979, n_test_samples=24
g-svr: mae=21.279/21.279, mstd=4.457, n_test_samples=24
g-lr: mae=24965.406/24965.406, mstd=13.220, n_test_samples=24
g-svr-default: mae=27.153/27.153, mstd=43.771, n_test_samples=24
g-poly2: mae=16440.963/16440.963, mstd=173.970, n_test_samples=24
g-mlp5: mae=25.763/25.763, mstd=48.796, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-svr: mae=43.500/43.500, mstd=23.661, n_test_samples=24
gl-lr: mae=45.600/45.600, mstd=10.454, n_test_samples=24
gl-svr-default: mae=26.500/26.500, mstd=46.495, n_test_samples=24
gl-poly2: mae=23.621/23.621, mstd=3.693, n_test_samples=24
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-mlp5: mae=27.915/27.915, mstd=43.989, n_test_samples=24
gp-svr: mae=37.857/37.857, mstd=35.835, n_test_samples=24
gp-lr: mae=29.539/29.539, mstd=42.059, n_test_samples=24
gp-svr-default: mae=25.889/25.889, mstd=49.032, n_test_samples=24
gp-poly2: mae=34.178/34.178, mstd=50.980, n_test_samples=24
gp-mlp5: mae=1147.236/1147.236, mstd=51.042, n_test_samples=24
glp-svr: mae=34.463/34.463, mstd=37.882, n_test_samples=24
glp-lr: mae=26.515/26.515, mstd=46.467, n_test_samples=24
glp-svr-default: mae=25.889/25.889, mstd=49.032, n_test_samples=24
glp-poly2: mae=33.308/33.308, mstd=50.980, n_test_samples=24
glp-mlp5: mae=1919.792/1919.792, mstd=50.905, n_test_samples=24
100%|██████████| 515/515 [00:00<00:00, 3570357.95it/s]
100%|██████████| 23/23 [00:00<00:00, 434545.01it/s]
p-svr: mae=44.631/44.631, mstd=40.550, n_test_samples=23
p-lr: mae=33.489/33.489, mstd=49.529, n_test_samples=23
p-svr-default: mae=31.083/31.083, mstd=56.587, n_test_samples=23
p-poly2: mae=39.670/39.670, mstd=58.700, n_test_samples=23
p-mlp5: mae=111942.591/111942.591, mstd=58.695, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-svr: mae=62.870/62.870, mstd=33.722, n_test_samples=23
l-lr: mae=10.343/10.343, mstd=3.828, n_test_samples=23
l-svr-default: mae=30.951/30.951, mstd=54.647, n_test_samples=23
l-poly2: mae=9.439/9.439, mstd=5.476, n_test_samples=23
l-mlp5: mae=40.098/40.098, mstd=58.698, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
g-svr: mae=11.755/11.755, mstd=12.840, n_test_samples=23
g-lr: mae=14841.921/14841.921, mstd=5.927, n_test_samples=23
g-svr-default: mae=30.932/30.932, mstd=52.004, n_test_samples=23
g-poly2: mae=240.872/240.872, mstd=123.706, n_test_samples=23
g-mlp5: mae=31.044/31.044, mstd=56.631, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-svr: mae=61.922/61.922, mstd=33.958, n_test_samples=23
gl-lr: mae=84.513/84.513, mstd=5.914, n_test_samples=23
gl-svr-default: mae=30.951/30.951, mstd=54.641, n_test_samples=23
gl-poly2: mae=37.226/37.226, mstd=14.998, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-mlp5: mae=33.210/33.210, mstd=49.757, n_test_samples=23
gp-svr: mae=45.942/45.942, mstd=39.930, n_test_samples=23
gp-lr: mae=33.489/33.489, mstd=49.529, n_test_samples=23
gp-svr-default: mae=31.082/31.082, mstd=56.584, n_test_samples=23
gp-poly2: mae=39.670/39.670, mstd=58.700, n_test_samples=23
gp-mlp5: mae=2181.849/2181.849, mstd=58.756, n_test_samples=23
glp-svr: mae=37.919/37.919, mstd=44.824, n_test_samples=23
glp-lr: mae=31.640/31.640, mstd=52.607, n_test_samples=23
glp-svr-default: mae=31.082/31.082, mstd=56.584, n_test_samples=23
glp-poly2: mae=37.747/37.747, mstd=58.700, n_test_samples=23
glp-mlp5: mae=3692.546/3692.546, mstd=58.611, n_test_samples=23
100%|██████████| 515/515 [00:00<00:00, 3705088.44it/s]
100%|██████████| 23/23 [00:00<00:00, 1134929.32it/s]
p-svr: mae=41.967/41.967, mstd=18.084, n_test_samples=23
p-lr: mae=23.980/23.980, mstd=23.886, n_test_samples=23
p-svr-default: mae=17.966/17.966, mstd=29.985, n_test_samples=23
p-poly2: mae=22.776/22.776, mstd=33.423, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
p-mlp5: mae=40592.896/40592.896, mstd=33.417, n_test_samples=23
l-svr: mae=12.684/12.684, mstd=18.874, n_test_samples=23
l-lr: mae=24.697/24.697, mstd=31.534, n_test_samples=23
l-svr-default: mae=19.553/19.553, mstd=27.539, n_test_samples=23
l-poly2: mae=25.569/25.569, mstd=28.935, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
l-mlp5: mae=22.972/22.972, mstd=33.421, n_test_samples=23
g-svr: mae=22.166/22.166, mstd=29.639, n_test_samples=23
g-lr: mae=5344.399/5344.399, mstd=33.772, n_test_samples=23
g-svr-default: mae=20.401/20.401, mstd=25.213, n_test_samples=23
g-poly2: mae=2043.406/2043.406, mstd=105.333, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
g-mlp5: mae=17.805/17.805, mstd=29.810, n_test_samples=23
gl-svr: mae=47.160/47.160, mstd=10.420, n_test_samples=23
gl-lr: mae=17.646/17.646, mstd=30.853, n_test_samples=23
gl-svr-default: mae=19.589/19.589, mstd=27.492, n_test_samples=23
gl-poly2: mae=49.455/49.455, mstd=17.902, n_test_samples=23
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gl-mlp5: mae=21.704/21.704, mstd=25.301, n_test_samples=23
gp-svr: mae=44.214/44.214, mstd=17.616, n_test_samples=23
gp-lr: mae=23.980/23.980, mstd=23.886, n_test_samples=23
gp-svr-default: mae=17.958/17.958, mstd=30.001, n_test_samples=23
gp-poly2: mae=22.776/22.776, mstd=33.423, n_test_samples=23
gp-mlp5: mae=799.792/799.792, mstd=33.487, n_test_samples=23
glp-svr: mae=32.813/32.813, mstd=20.000, n_test_samples=23
glp-lr: mae=19.762/19.762, mstd=27.276, n_test_samples=23
glp-svr-default: mae=17.959/17.959, mstd=30.000, n_test_samples=23
glp-poly2: mae=22.177/22.177, mstd=33.423, n_test_samples=23
glp-mlp5: mae=1322.615/1322.615, mstd=33.344, n_test_samples=23
100%|██████████| 524/524 [00:00<00:00, 3516504.47it/s]
100%|██████████| 14/14 [00:00<00:00, 827045.86it/s]
p-svr: mae=17.601/17.601, mstd=10.627, n_test_samples=14
p-lr: mae=16.305/16.305, mstd=10.375, n_test_samples=14
p-svr-default: mae=11.425/11.425, mstd=6.032, n_test_samples=14
p-poly2: mae=22.744/22.744, mstd=11.761, n_test_samples=14
p-mlp5: mae=1490.337/1490.337, mstd=11.761, n_test_samples=14
l-svr: mae=31.341/31.341, mstd=10.507, n_test_samples=14
l-lr: mae=13.260/13.260, mstd=8.428, n_test_samples=14
l-svr-default: mae=20.989/20.989, mstd=11.761, n_test_samples=14
l-poly2: mae=19.133/19.133, mstd=8.283, n_test_samples=14
l-mlp5: mae=10.369/10.369, mstd=7.785, n_test_samples=14
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
g-svr: mae=7.544/7.544, mstd=4.942, n_test_samples=14
g-lr: mae=7950.245/7950.245, mstd=8.330, n_test_samples=14
g-svr-default: mae=15.740/15.740, mstd=11.698, n_test_samples=14
g-poly2: mae=1137.515/1137.515, mstd=6.652, n_test_samples=14
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
g-mlp5: mae=11.921/11.921, mstd=9.675, n_test_samples=14
gl-svr: mae=18.916/18.916, mstd=10.725, n_test_samples=14
gl-lr: mae=19.560/19.560, mstd=8.332, n_test_samples=14
gl-svr-default: mae=20.933/20.933, mstd=11.761, n_test_samples=14
gl-poly2: mae=5.737/5.737, mstd=4.267, n_test_samples=14
gl-mlp5: mae=10.166/10.166, mstd=7.119, n_test_samples=14
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
gp-svr: mae=19.579/19.579, mstd=11.071, n_test_samples=14
gp-lr: mae=16.305/16.305, mstd=10.375, n_test_samples=14
gp-svr-default: mae=11.301/11.301, mstd=5.894, n_test_samples=14
gp-poly2: mae=22.744/22.744, mstd=11.761, n_test_samples=14
gp-mlp5: mae=11.774/11.774, mstd=6.545, n_test_samples=14
glp-svr: mae=10.999/10.999, mstd=5.668, n_test_samples=14
glp-lr: mae=14.593/14.593, mstd=9.582, n_test_samples=14
glp-svr-default: mae=11.300/11.300, mstd=5.894, n_test_samples=14
glp-poly2: mae=10.171/10.171, mstd=6.463, n_test_samples=14
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
glp-mlp5: mae=110.858/110.858, mstd=11.761, n_test_samples=14

done

# unseen arch - ~593 set

## densenet161 65
embedding generation time, mean: 1.62s, std: 1.46s
embedding generation time, mean: 2.72s, std: 0.11s
svr prediction time, mean: 0.00s, std: 0.00s
svr: mae=84.574/84.574, mstd=75.800, n_test_samples=24
densenet161 2 node(s), actual=293.9s, pred=143.82s
densenet161 4 node(s), actual=151.04s, pred=124.75s
densenet161 6 node(s), actual=100.33s, pred=118.03s
densenet161 8 node(s), actual=77.25s, pred=114.66s
densenet161 1 node(s), actual=588.02s, pred=169.46s
densenet161 3 node(s), actual=197.37s, pred=131.37s
densenet161 5 node(s), actual=119.94s, pred=120.72s
densenet161 7 node(s), actual=87.5s, pred=116.10s
densenet161 20 node(s), actual=32.13s, pred=108.65s
densenet161 20 node(s), actual=31.07s, pred=108.65s
densenet161 18 node(s), actual=34.62s, pred=109.09s
densenet161 16 node(s), actual=39.36s, pred=109.65s
densenet161 14 node(s), actual=43.65s, pred=110.36s
densenet161 12 node(s), actual=50.84s, pred=111.31s
densenet161 30 node(s), actual=19.05s, pred=107.33s
densenet161 28 node(s), actual=20.48s, pred=107.52s
densenet161 26 node(s), actual=21.95s, pred=107.74s
densenet161 40 node(s), actual=16.85s, pred=106.68s
densenet161 38 node(s), actual=17.42s, pred=106.78s
densenet161 36 node(s), actual=19.54s, pred=106.90s
densenet161 34 node(s), actual=20.46s, pred=107.02s
densenet161 32 node(s), actual=21.56s, pred=107.17s
densenet161 24 node(s), actual=27.6s, pred=107.99s
densenet161 22 node(s), actual=30.19s, pred=108.29s
lr prediction time, mean: 0.00s, std: 0.00s
lr: mae=245559.941/245559.941, mstd=59.649, n_test_samples=24
densenet161 2 node(s), actual=293.9s, pred=-245365.38s
densenet161 4 node(s), actual=151.04s, pred=-245441.41s
densenet161 6 node(s), actual=100.33s, pred=-245466.72s
densenet161 8 node(s), actual=77.25s, pred=-245479.41s
densenet161 1 node(s), actual=588.02s, pred=-245213.38s
densenet161 3 node(s), actual=197.37s, pred=-245416.06s
densenet161 5 node(s), actual=119.94s, pred=-245456.59s
densenet161 7 node(s), actual=87.5s, pred=-245473.97s
densenet161 20 node(s), actual=32.13s, pred=-245502.22s
densenet161 20 node(s), actual=31.07s, pred=-245502.22s
densenet161 18 node(s), actual=34.62s, pred=-245500.50s
densenet161 16 node(s), actual=39.36s, pred=-245498.41s
densenet161 14 node(s), actual=43.65s, pred=-245495.69s
densenet161 12 node(s), actual=50.84s, pred=-245492.06s
densenet161 30 node(s), actual=19.05s, pred=-245507.28s
densenet161 28 node(s), actual=20.48s, pred=-245506.56s
densenet161 26 node(s), actual=21.95s, pred=-245505.72s
densenet161 40 node(s), actual=16.85s, pred=-245509.81s
densenet161 38 node(s), actual=17.42s, pred=-245509.41s
densenet161 36 node(s), actual=19.54s, pred=-245508.97s
densenet161 34 node(s), actual=20.46s, pred=-245508.47s
densenet161 32 node(s), actual=21.56s, pred=-245507.91s
densenet161 24 node(s), actual=27.6s, pred=-245504.75s
densenet161 22 node(s), actual=30.19s, pred=-245503.59s
svr-default prediction time, mean: 0.00s, std: 0.00s
svr-default: mae=64.947/64.947, mstd=122.523, n_test_samples=24
densenet161 2 node(s), actual=293.9s, pred=23.78s
densenet161 4 node(s), actual=151.04s, pred=23.48s
densenet161 6 node(s), actual=100.33s, pred=23.37s
densenet161 8 node(s), actual=77.25s, pred=23.32s
densenet161 1 node(s), actual=588.02s, pred=24.17s
densenet161 3 node(s), actual=197.37s, pred=23.59s
densenet161 5 node(s), actual=119.94s, pred=23.42s
densenet161 7 node(s), actual=87.5s, pred=23.34s
densenet161 20 node(s), actual=32.13s, pred=23.21s
densenet161 20 node(s), actual=31.07s, pred=23.21s
densenet161 18 node(s), actual=34.62s, pred=23.22s
densenet161 16 node(s), actual=39.36s, pred=23.23s
densenet161 14 node(s), actual=43.65s, pred=23.24s
densenet161 12 node(s), actual=50.84s, pred=23.26s
densenet161 30 node(s), actual=19.05s, pred=23.19s
densenet161 28 node(s), actual=20.48s, pred=23.19s
densenet161 26 node(s), actual=21.95s, pred=23.19s
densenet161 40 node(s), actual=16.85s, pred=23.17s
densenet161 38 node(s), actual=17.42s, pred=23.18s
densenet161 36 node(s), actual=19.54s, pred=23.18s
densenet161 34 node(s), actual=20.46s, pred=23.18s
densenet161 32 node(s), actual=21.56s, pred=23.18s
densenet161 24 node(s), actual=27.6s, pred=23.20s
densenet161 22 node(s), actual=30.19s, pred=23.20s
poly2 prediction time, mean: 0.00s, std: 0.00s
poly2: mae=34734.095/34734.095, mstd=1911.894, n_test_samples=24
densenet161 2 node(s), actual=293.9s, pred=38258.79s
densenet161 4 node(s), actual=151.04s, pred=35852.92s
densenet161 6 node(s), actual=100.33s, pred=35050.83s
densenet161 8 node(s), actual=77.25s, pred=34649.75s
densenet161 1 node(s), actual=588.02s, pred=43068.66s
densenet161 3 node(s), actual=197.37s, pred=36654.94s
densenet161 5 node(s), actual=119.94s, pred=35371.68s
densenet161 7 node(s), actual=87.5s, pred=34821.65s
densenet161 20 node(s), actual=32.13s, pred=33927.78s
densenet161 20 node(s), actual=31.07s, pred=33927.78s
densenet161 18 node(s), actual=34.62s, pred=33981.27s
densenet161 16 node(s), actual=39.36s, pred=34048.12s
densenet161 14 node(s), actual=43.65s, pred=34134.07s
densenet161 12 node(s), actual=50.84s, pred=34248.67s
densenet161 30 node(s), actual=19.05s, pred=33767.34s
densenet161 28 node(s), actual=20.48s, pred=33790.26s
densenet161 26 node(s), actual=21.95s, pred=33816.71s
densenet161 40 node(s), actual=16.85s, pred=33687.11s
densenet161 38 node(s), actual=17.42s, pred=33699.78s
densenet161 36 node(s), actual=19.54s, pred=33713.86s
densenet161 34 node(s), actual=20.46s, pred=33729.59s
densenet161 32 node(s), actual=21.56s, pred=33747.28s
densenet161 24 node(s), actual=27.6s, pred=33847.56s
densenet161 22 node(s), actual=30.19s, pred=33884.02s
mlp5 prediction time, mean: 0.00s, std: 0.00s
mlp5: mae=74.887/74.887, mstd=123.620, n_test_samples=24
densenet161 2 node(s), actual=293.9s, pred=11.62s
densenet161 4 node(s), actual=151.04s, pred=11.21s
densenet161 6 node(s), actual=100.33s, pred=11.07s
densenet161 8 node(s), actual=77.25s, pred=11.01s
densenet161 1 node(s), actual=588.02s, pred=12.45s
densenet161 3 node(s), actual=197.37s, pred=11.35s
densenet161 5 node(s), actual=119.94s, pred=11.13s
densenet161 7 node(s), actual=87.5s, pred=11.03s
densenet161 20 node(s), actual=32.13s, pred=10.88s
densenet161 20 node(s), actual=31.07s, pred=10.88s
densenet161 18 node(s), actual=34.62s, pred=10.89s
densenet161 16 node(s), actual=39.36s, pred=10.90s
densenet161 14 node(s), actual=43.65s, pred=10.92s
densenet161 12 node(s), actual=50.84s, pred=10.94s
densenet161 30 node(s), actual=19.05s, pred=10.85s
densenet161 28 node(s), actual=20.48s, pred=10.86s
densenet161 26 node(s), actual=21.95s, pred=10.86s
densenet161 40 node(s), actual=16.85s, pred=10.84s
densenet161 38 node(s), actual=17.42s, pred=10.84s
densenet161 36 node(s), actual=19.54s, pred=10.85s
densenet161 34 node(s), actual=20.46s, pred=10.85s
densenet161 32 node(s), actual=21.56s, pred=10.85s
densenet161 24 node(s), actual=27.6s, pred=10.87s
densenet161 22 node(s), actual=30.19s, pred=10.87s

## mobilenet_v3_large 16
embedding generation time, mean: 0.79s, std: 0.14s
svr prediction time, mean: 0.00s, std: 0.00s
svr: mae=15.690/15.690, mstd=16.717, n_test_samples=23
mobilenet_v3_large 2 node(s), actual=135.13s, pred=98.55s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=46.14s
mobilenet_v3_large 6 node(s), actual=45.98s, pred=28.58s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=19.91s
mobilenet_v3_large 1 node(s), actual=272.08s, pred=186.69s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=63.80s
mobilenet_v3_large 5 node(s), actual=55.76s, pred=35.57s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=23.61s
mobilenet_v3_large 20 node(s), actual=13.9s, pred=4.63s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=5.74s
mobilenet_v3_large 16 node(s), actual=17.93s, pred=7.14s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=8.94s
mobilenet_v3_large 12 node(s), actual=23.69s, pred=11.36s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=1.30s
mobilenet_v3_large 28 node(s), actual=8.77s, pred=1.77s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=2.32s
mobilenet_v3_large 40 node(s), actual=7.47s, pred=-0.35s
mobilenet_v3_large 38 node(s), actual=7.64s, pred=-0.09s
mobilenet_v3_large 36 node(s), actual=6.12s, pred=0.20s
mobilenet_v3_large 34 node(s), actual=6.59s, pred=0.52s
mobilenet_v3_large 32 node(s), actual=7.01s, pred=0.89s
mobilenet_v3_large 24 node(s), actual=9.46s, pred=2.96s
mobilenet_v3_large 22 node(s), actual=9.86s, pred=3.72s
lr prediction time, mean: 0.00s, std: 0.00s
lr: mae=11607.400/11607.400, mstd=17.449, n_test_samples=23
mobilenet_v3_large 2 node(s), actual=135.13s, pred=11772.09s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=11683.69s
mobilenet_v3_large 6 node(s), actual=45.98s, pred=11654.22s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=11639.48s
mobilenet_v3_large 1 node(s), actual=272.08s, pred=11948.91s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=11713.16s
mobilenet_v3_large 5 node(s), actual=55.76s, pred=11666.00s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=11645.80s
mobilenet_v3_large 20 node(s), actual=13.9s, pred=11612.97s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=11614.92s
mobilenet_v3_large 16 node(s), actual=17.93s, pred=11617.38s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=11620.55s
mobilenet_v3_large 12 node(s), actual=23.69s, pred=11624.75s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=11607.06s
mobilenet_v3_large 28 node(s), actual=8.77s, pred=11607.91s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=11608.88s
mobilenet_v3_large 40 node(s), actual=7.47s, pred=11604.12s
mobilenet_v3_large 38 node(s), actual=7.64s, pred=11604.59s
mobilenet_v3_large 36 node(s), actual=6.12s, pred=11605.11s
mobilenet_v3_large 34 node(s), actual=6.59s, pred=11605.69s
mobilenet_v3_large 32 node(s), actual=7.01s, pred=11606.33s
mobilenet_v3_large 24 node(s), actual=9.46s, pred=11610.02s
mobilenet_v3_large 22 node(s), actual=9.86s, pred=11611.36s
svr-default prediction time, mean: 0.00s, std: 0.00s
svr-default: mae=31.359/31.359, mstd=52.071, n_test_samples=23
mobilenet_v3_large 2 node(s), actual=135.13s, pred=23.03s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=22.35s
mobilenet_v3_large 6 node(s), actual=45.98s, pred=22.13s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=22.01s
mobilenet_v3_large 1 node(s), actual=272.08s, pred=24.21s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=22.58s
mobilenet_v3_large 5 node(s), actual=55.76s, pred=22.22s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=22.06s
mobilenet_v3_large 20 node(s), actual=13.9s, pred=21.81s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=21.83s
mobilenet_v3_large 16 node(s), actual=17.93s, pred=21.85s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=21.87s
mobilenet_v3_large 12 node(s), actual=23.69s, pred=21.90s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=21.77s
mobilenet_v3_large 28 node(s), actual=8.77s, pred=21.77s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=21.78s
mobilenet_v3_large 40 node(s), actual=7.47s, pred=21.75s
mobilenet_v3_large 38 node(s), actual=7.64s, pred=21.75s
mobilenet_v3_large 36 node(s), actual=6.12s, pred=21.75s
mobilenet_v3_large 34 node(s), actual=6.59s, pred=21.76s
mobilenet_v3_large 32 node(s), actual=7.01s, pred=21.76s
mobilenet_v3_large 24 node(s), actual=9.46s, pred=21.79s
mobilenet_v3_large 22 node(s), actual=9.86s, pred=21.80s
poly2 prediction time, mean: 0.00s, std: 0.00s
poly2: mae=2840.624/2840.624, mstd=181.240, n_test_samples=23
mobilenet_v3_large 2 node(s), actual=135.13s, pred=-2406.74s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=-2685.48s
mobilenet_v3_large 6 node(s), actual=45.98s, pred=-2778.53s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=-2825.05s
mobilenet_v3_large 1 node(s), actual=272.08s, pred=-1849.95s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=-2592.59s
mobilenet_v3_large 5 node(s), actual=55.76s, pred=-2741.31s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=-2805.08s
mobilenet_v3_large 20 node(s), actual=13.9s, pred=-2908.73s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=-2902.55s
mobilenet_v3_large 16 node(s), actual=17.93s, pred=-2894.78s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=-2884.80s
mobilenet_v3_large 12 node(s), actual=23.69s, pred=-2871.55s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=-2927.38s
mobilenet_v3_large 28 node(s), actual=8.77s, pred=-2924.69s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=-2921.61s
mobilenet_v3_large 40 node(s), actual=7.47s, pred=-2936.70s
mobilenet_v3_large 38 node(s), actual=7.64s, pred=-2935.20s
mobilenet_v3_large 36 node(s), actual=6.12s, pred=-2933.59s
mobilenet_v3_large 34 node(s), actual=6.59s, pred=-2931.73s
mobilenet_v3_large 32 node(s), actual=7.01s, pred=-2929.72s
mobilenet_v3_large 24 node(s), actual=9.46s, pred=-2918.05s
mobilenet_v3_large 22 node(s), actual=9.86s, pred=-2913.79s
mlp5 prediction time, mean: 0.00s, std: 0.00s
mlp5: mae=32.848/32.848, mstd=58.492, n_test_samples=23
mobilenet_v3_large 2 node(s), actual=135.13s, pred=7.27s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=7.10s
mobilenet_v3_large 6 node(s), actual=45.98s, pred=7.04s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=7.01s
mobilenet_v3_large 1 node(s), actual=272.08s, pred=7.62s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=7.16s
mobilenet_v3_large 5 node(s), actual=55.76s, pred=7.06s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=7.02s
mobilenet_v3_large 20 node(s), actual=13.9s, pred=6.96s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=6.96s
mobilenet_v3_large 16 node(s), actual=17.93s, pred=6.97s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=6.97s
mobilenet_v3_large 12 node(s), actual=23.69s, pred=6.98s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=6.95s
mobilenet_v3_large 28 node(s), actual=8.77s, pred=6.95s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=6.95s
mobilenet_v3_large 40 node(s), actual=7.47s, pred=6.94s
mobilenet_v3_large 38 node(s), actual=7.64s, pred=6.94s
mobilenet_v3_large 36 node(s), actual=6.12s, pred=6.94s
mobilenet_v3_large 34 node(s), actual=6.59s, pred=6.95s
mobilenet_v3_large 32 node(s), actual=7.01s, pred=6.95s
mobilenet_v3_large 24 node(s), actual=9.46s, pred=6.95s
mobilenet_v3_large 22 node(s), actual=9.86s, pred=6.96s

## mobilenet_v3_small 24
embedding generation time, mean: 0.58s, std: 0.12s
svr prediction time, mean: 0.00s, std: 0.00s
svr: mae=23.745/23.745, mstd=28.412, n_test_samples=23
mobilenet_v3_small 2 node(s), actual=77.09s, pred=157.33s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=79.12s
mobilenet_v3_small 6 node(s), actual=25.96s, pred=53.10s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=40.32s
mobilenet_v3_small 1 node(s), actual=155.05s, pred=283.80s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=105.43s
mobilenet_v3_small 5 node(s), actual=31.23s, pred=63.45s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=45.77s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=17.91s
mobilenet_v3_small 18 node(s), actual=8.78s, pred=19.54s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=21.59s
mobilenet_v3_small 14 node(s), actual=11.32s, pred=24.23s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=27.77s
mobilenet_v3_small 30 node(s), actual=4.65s, pred=13.06s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=13.75s
mobilenet_v3_small 26 node(s), actual=5.49s, pred=14.55s
mobilenet_v3_small 40 node(s), actual=4.09s, pred=10.65s
mobilenet_v3_small 38 node(s), actual=4.31s, pred=11.03s
mobilenet_v3_small 36 node(s), actual=3.99s, pred=11.45s
mobilenet_v3_small 34 node(s), actual=4.37s, pred=11.93s
mobilenet_v3_small 32 node(s), actual=4.55s, pred=12.46s
mobilenet_v3_small 24 node(s), actual=5.99s, pred=15.48s
mobilenet_v3_small 22 node(s), actual=6.6s, pred=16.58s
lr prediction time, mean: 0.00s, std: 0.00s
lr: mae=5629.389/5629.389, mstd=46.730, n_test_samples=23
mobilenet_v3_small 2 node(s), actual=77.09s, pred=5783.73s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=5690.64s
mobilenet_v3_small 6 node(s), actual=25.96s, pred=5659.59s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=5644.08s
mobilenet_v3_small 1 node(s), actual=155.05s, pred=5969.94s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=5721.67s
mobilenet_v3_small 5 node(s), actual=31.23s, pred=5672.02s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=5650.73s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=5616.16s
mobilenet_v3_small 18 node(s), actual=8.78s, pred=5618.22s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=5620.81s
mobilenet_v3_small 14 node(s), actual=11.32s, pred=5624.12s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=5628.56s
mobilenet_v3_small 30 node(s), actual=4.65s, pred=5609.94s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=5610.83s
mobilenet_v3_small 26 node(s), actual=5.49s, pred=5611.86s
mobilenet_v3_small 40 node(s), actual=4.09s, pred=5606.84s
mobilenet_v3_small 38 node(s), actual=4.31s, pred=5607.33s
mobilenet_v3_small 36 node(s), actual=3.99s, pred=5607.88s
mobilenet_v3_small 34 node(s), actual=4.37s, pred=5608.48s
mobilenet_v3_small 32 node(s), actual=4.55s, pred=5609.17s
mobilenet_v3_small 24 node(s), actual=5.99s, pred=5613.05s
mobilenet_v3_small 22 node(s), actual=6.6s, pred=5614.45s
svr-default prediction time, mean: 0.00s, std: 0.00s
svr-default: mae=21.152/21.152, mstd=25.242, n_test_samples=23
mobilenet_v3_small 2 node(s), actual=77.09s, pred=24.18s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=23.57s
mobilenet_v3_small 6 node(s), actual=25.96s, pred=23.36s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=23.25s
mobilenet_v3_small 1 node(s), actual=155.05s, pred=25.18s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=23.78s
mobilenet_v3_small 5 node(s), actual=31.23s, pred=23.44s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=23.30s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=23.06s
mobilenet_v3_small 18 node(s), actual=8.78s, pred=23.08s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=23.09s
mobilenet_v3_small 14 node(s), actual=11.32s, pred=23.12s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=23.15s
mobilenet_v3_small 30 node(s), actual=4.65s, pred=23.02s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=23.03s
mobilenet_v3_small 26 node(s), actual=5.49s, pred=23.03s
mobilenet_v3_small 40 node(s), actual=4.09s, pred=23.00s
mobilenet_v3_small 38 node(s), actual=4.31s, pred=23.00s
mobilenet_v3_small 36 node(s), actual=3.99s, pred=23.01s
mobilenet_v3_small 34 node(s), actual=4.37s, pred=23.01s
mobilenet_v3_small 32 node(s), actual=4.55s, pred=23.01s
mobilenet_v3_small 24 node(s), actual=5.99s, pred=23.04s
mobilenet_v3_small 22 node(s), actual=6.6s, pred=23.05s
poly2 prediction time, mean: 0.00s, std: 0.00s
poly2: mae=11142.074/11142.074, mstd=27.537, n_test_samples=23
mobilenet_v3_small 2 node(s), actual=77.09s, pred=11265.46s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=11194.49s
mobilenet_v3_small 6 node(s), actual=25.96s, pred=11170.71s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=11158.82s
mobilenet_v3_small 1 node(s), actual=155.05s, pred=11405.93s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=11218.18s
mobilenet_v3_small 5 node(s), actual=31.23s, pred=11180.24s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=11163.94s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=11137.35s
mobilenet_v3_small 18 node(s), actual=8.78s, pred=11138.95s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=11140.96s
mobilenet_v3_small 14 node(s), actual=11.32s, pred=11143.52s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=11146.92s
mobilenet_v3_small 30 node(s), actual=4.65s, pred=11132.62s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=11133.30s
mobilenet_v3_small 26 node(s), actual=5.49s, pred=11134.09s
mobilenet_v3_small 40 node(s), actual=4.09s, pred=11130.23s
mobilenet_v3_small 38 node(s), actual=4.31s, pred=11130.59s
mobilenet_v3_small 36 node(s), actual=3.99s, pred=11131.00s
mobilenet_v3_small 34 node(s), actual=4.37s, pred=11131.48s
mobilenet_v3_small 32 node(s), actual=4.55s, pred=11132.02s
mobilenet_v3_small 24 node(s), actual=5.99s, pred=11135.00s
mobilenet_v3_small 22 node(s), actual=6.6s, pred=11136.05s
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
mlp5 prediction time, mean: 0.00s, std: 0.00s
mlp5: mae=17.560/17.560, mstd=30.197, n_test_samples=23
mobilenet_v3_small 2 node(s), actual=77.09s, pred=12.14s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=11.76s
mobilenet_v3_small 6 node(s), actual=25.96s, pred=11.63s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=11.56s
mobilenet_v3_small 1 node(s), actual=155.05s, pred=12.92s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=11.89s
mobilenet_v3_small 5 node(s), actual=31.23s, pred=11.68s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=11.59s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=11.45s
mobilenet_v3_small 18 node(s), actual=8.78s, pred=11.46s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=11.47s
mobilenet_v3_small 14 node(s), actual=11.32s, pred=11.48s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=11.50s
mobilenet_v3_small 30 node(s), actual=4.65s, pred=11.42s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=11.43s
mobilenet_v3_small 26 node(s), actual=5.49s, pred=11.43s
mobilenet_v3_small 40 node(s), actual=4.09s, pred=11.41s
mobilenet_v3_small 38 node(s), actual=4.31s, pred=11.41s
mobilenet_v3_small 36 node(s), actual=3.99s, pred=11.41s
mobilenet_v3_small 34 node(s), actual=4.37s, pred=11.42s
mobilenet_v3_small 32 node(s), actual=4.55s, pred=11.42s
mobilenet_v3_small 24 node(s), actual=5.99s, pred=11.44s
mobilenet_v3_small 22 node(s), actual=6.6s, pred=11.44s

## resnet18 11
embedding generation time, mean: 1.66s, std: 1.34s
embedding generation time, mean: 0.42s, std: 0.01s
svr prediction time, mean: 0.00s, std: 0.00s
svr: mae=11.321/11.321, mstd=16.166, n_test_samples=33
resnet18 2 node(s), actual=116.32s, pred=63.14s
resnet18 6 node(s), actual=40.36s, pred=18.67s
resnet18 10 node(s), actual=24.52s, pred=11.77s
resnet18 14 node(s), actual=17.42s, pred=9.05s
resnet18 18 node(s), actual=13.99s, pred=7.61s
resnet18 1 node(s), actual=229.6s, pred=144.90s
resnet18 4 node(s), actual=58.88s, pred=28.33s
resnet18 8 node(s), actual=30.45s, pred=14.27s
resnet18 12 node(s), actual=20.55s, pred=10.17s
resnet18 16 node(s), actual=16.28s, pred=8.23s
resnet18 20 node(s), actual=13.22s, pred=7.11s
resnet18 20 node(s), actual=12.7s, pred=7.11s
resnet18 18 node(s), actual=13.35s, pred=7.61s
resnet18 19 node(s), actual=13.18s, pred=7.34s
resnet18 20 node(s), actual=12.56s, pred=7.11s
resnet18 20 node(s), actual=12.55s, pred=7.11s
resnet18 20 node(s), actual=12.57s, pred=7.11s
resnet18 20 node(s), actual=12.52s, pred=7.11s
resnet18 18 node(s), actual=14.01s, pred=7.61s
resnet18 16 node(s), actual=16.1s, pred=8.23s
resnet18 14 node(s), actual=17.78s, pred=9.05s
resnet18 12 node(s), actual=21.08s, pred=10.17s
resnet18 30 node(s), actual=8.38s, pred=5.66s
resnet18 28 node(s), actual=8.41s, pred=5.86s
resnet18 26 node(s), actual=9.27s, pred=6.10s
resnet18 24 node(s), actual=10.26s, pred=6.38s
resnet18 40 node(s), actual=7.12s, pred=4.95s
resnet18 38 node(s), actual=7.37s, pred=5.06s
resnet18 36 node(s), actual=9.18s, pred=5.18s
resnet18 34 node(s), actual=9.85s, pred=5.32s
resnet18 32 node(s), actual=9.46s, pred=5.48s
resnet18 24 node(s), actual=12.52s, pred=6.38s
resnet18 22 node(s), actual=13.69s, pred=6.71s
lr prediction time, mean: 0.00s, std: 0.00s
lr: mae=3691.018/3691.018, mstd=24.122, n_test_samples=33
resnet18 2 node(s), actual=116.32s, pred=-3522.44s
resnet18 6 node(s), actual=40.36s, pred=-3643.14s
resnet18 10 node(s), actual=24.52s, pred=-3667.28s
resnet18 14 node(s), actual=17.42s, pred=-3677.62s
resnet18 18 node(s), actual=13.99s, pred=-3683.37s
resnet18 1 node(s), actual=229.6s, pred=-3341.39s
resnet18 4 node(s), actual=58.88s, pred=-3612.96s
resnet18 8 node(s), actual=30.45s, pred=-3658.23s
resnet18 12 node(s), actual=20.55s, pred=-3673.31s
resnet18 16 node(s), actual=16.28s, pred=-3680.86s
resnet18 20 node(s), actual=13.22s, pred=-3685.38s
resnet18 20 node(s), actual=12.7s, pred=-3685.38s
resnet18 18 node(s), actual=13.35s, pred=-3683.37s
resnet18 19 node(s), actual=13.18s, pred=-3684.43s
resnet18 20 node(s), actual=12.56s, pred=-3685.38s
resnet18 20 node(s), actual=12.55s, pred=-3685.38s
resnet18 20 node(s), actual=12.57s, pred=-3685.38s
resnet18 20 node(s), actual=12.52s, pred=-3685.38s
resnet18 18 node(s), actual=14.01s, pred=-3683.37s
resnet18 16 node(s), actual=16.1s, pred=-3680.86s
resnet18 14 node(s), actual=17.78s, pred=-3677.62s
resnet18 12 node(s), actual=21.08s, pred=-3673.31s
resnet18 30 node(s), actual=8.38s, pred=-3691.42s
resnet18 28 node(s), actual=8.41s, pred=-3690.55s
resnet18 26 node(s), actual=9.27s, pred=-3689.56s
resnet18 24 node(s), actual=10.26s, pred=-3688.40s
resnet18 40 node(s), actual=7.12s, pred=-3694.44s
resnet18 38 node(s), actual=7.37s, pred=-3693.96s
resnet18 36 node(s), actual=9.18s, pred=-3693.43s
resnet18 34 node(s), actual=9.85s, pred=-3692.84s
resnet18 32 node(s), actual=9.46s, pred=-3692.17s
resnet18 24 node(s), actual=12.52s, pred=-3688.40s
resnet18 22 node(s), actual=13.69s, pred=-3687.03s
svr-default prediction time, mean: 0.00s, std: 0.00s
svr-default: mae=17.523/17.523, mstd=37.150, n_test_samples=33
resnet18 2 node(s), actual=116.32s, pred=21.39s
resnet18 6 node(s), actual=40.36s, pred=20.57s
resnet18 10 node(s), actual=24.52s, pred=20.41s
resnet18 14 node(s), actual=17.42s, pred=20.34s
resnet18 18 node(s), actual=13.99s, pred=20.31s
resnet18 1 node(s), actual=229.6s, pred=22.63s
resnet18 4 node(s), actual=58.88s, pred=20.77s
resnet18 8 node(s), actual=30.45s, pred=20.47s
resnet18 12 node(s), actual=20.55s, pred=20.37s
resnet18 16 node(s), actual=16.28s, pred=20.32s
resnet18 20 node(s), actual=13.22s, pred=20.30s
resnet18 20 node(s), actual=12.7s, pred=20.30s
resnet18 18 node(s), actual=13.35s, pred=20.31s
resnet18 19 node(s), actual=13.18s, pred=20.30s
resnet18 20 node(s), actual=12.56s, pred=20.30s
resnet18 20 node(s), actual=12.55s, pred=20.30s
resnet18 20 node(s), actual=12.57s, pred=20.30s
resnet18 20 node(s), actual=12.52s, pred=20.30s
resnet18 18 node(s), actual=14.01s, pred=20.31s
resnet18 16 node(s), actual=16.1s, pred=20.32s
resnet18 14 node(s), actual=17.78s, pred=20.34s
resnet18 12 node(s), actual=21.08s, pred=20.37s
resnet18 30 node(s), actual=8.38s, pred=20.26s
resnet18 28 node(s), actual=8.41s, pred=20.26s
resnet18 26 node(s), actual=9.27s, pred=20.27s
resnet18 24 node(s), actual=10.26s, pred=20.28s
resnet18 40 node(s), actual=7.12s, pred=20.24s
resnet18 38 node(s), actual=7.37s, pred=20.24s
resnet18 36 node(s), actual=9.18s, pred=20.25s
resnet18 34 node(s), actual=9.85s, pred=20.25s
resnet18 32 node(s), actual=9.46s, pred=20.25s
resnet18 24 node(s), actual=12.52s, pred=20.28s
resnet18 22 node(s), actual=13.69s, pred=20.29s
poly2 prediction time, mean: 0.00s, std: 0.00s
poly2: mae=6875.074/6875.074, mstd=102.226, n_test_samples=33
resnet18 2 node(s), actual=116.32s, pred=6767.61s
resnet18 6 node(s), actual=40.36s, pred=6880.14s
resnet18 10 node(s), actual=24.52s, pred=6902.56s
resnet18 14 node(s), actual=17.42s, pred=6912.15s
resnet18 18 node(s), actual=13.99s, pred=6917.48s
resnet18 1 node(s), actual=229.6s, pred=6597.35s
resnet18 4 node(s), actual=58.88s, pred=6852.08s
resnet18 8 node(s), actual=30.45s, pred=6894.15s
resnet18 12 node(s), actual=20.55s, pred=6908.16s
resnet18 16 node(s), actual=16.28s, pred=6915.15s
resnet18 20 node(s), actual=13.22s, pred=6919.35s
resnet18 20 node(s), actual=12.7s, pred=6919.35s
resnet18 18 node(s), actual=13.35s, pred=6917.48s
resnet18 19 node(s), actual=13.18s, pred=6918.47s
resnet18 20 node(s), actual=12.56s, pred=6919.35s
resnet18 20 node(s), actual=12.55s, pred=6919.35s
resnet18 20 node(s), actual=12.57s, pred=6919.35s
resnet18 20 node(s), actual=12.52s, pred=6919.35s
resnet18 18 node(s), actual=14.01s, pred=6917.48s
resnet18 16 node(s), actual=16.1s, pred=6915.15s
resnet18 14 node(s), actual=17.78s, pred=6912.15s
resnet18 12 node(s), actual=21.08s, pred=6908.16s
resnet18 30 node(s), actual=8.38s, pred=6924.94s
resnet18 28 node(s), actual=8.41s, pred=6924.14s
resnet18 26 node(s), actual=9.27s, pred=6923.22s
resnet18 24 node(s), actual=10.26s, pred=6922.14s
resnet18 40 node(s), actual=7.12s, pred=6927.73s
resnet18 38 node(s), actual=7.37s, pred=6927.29s
resnet18 36 node(s), actual=9.18s, pred=6926.80s
resnet18 34 node(s), actual=9.85s, pred=6926.25s
resnet18 32 node(s), actual=9.46s, pred=6925.64s
resnet18 24 node(s), actual=12.52s, pred=6922.14s
resnet18 22 node(s), actual=13.69s, pred=6920.87s
mlp5 prediction time, mean: 0.00s, std: 0.00s
mlp5: mae=18.597/18.597, mstd=40.907, n_test_samples=33
resnet18 2 node(s), actual=116.32s, pred=7.64s
resnet18 6 node(s), actual=40.36s, pred=7.12s
resnet18 10 node(s), actual=24.52s, pred=7.02s
resnet18 14 node(s), actual=17.42s, pred=6.97s
resnet18 18 node(s), actual=13.99s, pred=6.95s
resnet18 1 node(s), actual=229.6s, pred=8.42s
resnet18 4 node(s), actual=58.88s, pred=7.25s
resnet18 8 node(s), actual=30.45s, pred=7.05s
resnet18 12 node(s), actual=20.55s, pred=6.99s
resnet18 16 node(s), actual=16.28s, pred=6.96s
resnet18 20 node(s), actual=13.22s, pred=6.94s
resnet18 20 node(s), actual=12.7s, pred=6.94s
resnet18 18 node(s), actual=13.35s, pred=6.95s
resnet18 19 node(s), actual=13.18s, pred=6.94s
resnet18 20 node(s), actual=12.56s, pred=6.94s
resnet18 20 node(s), actual=12.55s, pred=6.94s
resnet18 20 node(s), actual=12.57s, pred=6.94s
resnet18 20 node(s), actual=12.52s, pred=6.94s
resnet18 18 node(s), actual=14.01s, pred=6.95s
resnet18 16 node(s), actual=16.1s, pred=6.96s
resnet18 14 node(s), actual=17.78s, pred=6.97s
resnet18 12 node(s), actual=21.08s, pred=6.99s
resnet18 30 node(s), actual=8.38s, pred=6.91s
resnet18 28 node(s), actual=8.41s, pred=6.92s
resnet18 26 node(s), actual=9.27s, pred=6.92s
resnet18 24 node(s), actual=10.26s, pred=6.92s
resnet18 40 node(s), actual=7.12s, pred=6.90s
resnet18 38 node(s), actual=7.37s, pred=6.90s
resnet18 36 node(s), actual=9.18s, pred=6.90s
resnet18 34 node(s), actual=9.85s, pred=6.91s
resnet18 32 node(s), actual=9.46s, pred=6.91s
resnet18 24 node(s), actual=12.52s, pred=6.92s
resnet18 22 node(s), actual=13.69s, pred=6.93s

## mobilenet_v2 8
embedding generation time, mean: 1.75s, std: 1.48s
embedding generation time, mean: 0.83s, std: 0.25s
svr prediction time, mean: 0.00s, std: 0.00s
svr: mae=8.122/8.122, mstd=7.023, n_test_samples=24
mobilenet_v2 1 node(s), actual=240.76s, pred=280.38s
mobilenet_v2 3 node(s), actual=80.37s, pred=83.89s
mobilenet_v2 5 node(s), actual=48.13s, pred=44.54s
mobilenet_v2 7 node(s), actual=34.19s, pred=28.72s
mobilenet_v2 20 node(s), actual=12.11s, pred=4.70s
mobilenet_v2 2 node(s), actual=119.78s, pred=135.89s
mobilenet_v2 4 node(s), actual=60.15s, pred=58.95s
mobilenet_v2 6 node(s), actual=40.36s, pred=35.22s
mobilenet_v2 8 node(s), actual=30.46s, pred=23.92s
mobilenet_v2 20 node(s), actual=11.97s, pred=4.70s
mobilenet_v2 18 node(s), actual=13.62s, pred=6.07s
mobilenet_v2 16 node(s), actual=15.68s, pred=7.80s
mobilenet_v2 14 node(s), actual=17.14s, pred=10.04s
mobilenet_v2 12 node(s), actual=20.51s, pred=13.06s
mobilenet_v2 30 node(s), actual=7.01s, pred=0.64s
mobilenet_v2 28 node(s), actual=7.64s, pred=1.21s
mobilenet_v2 26 node(s), actual=8.35s, pred=1.88s
mobilenet_v2 40 node(s), actual=6.28s, pred=-1.36s
mobilenet_v2 38 node(s), actual=6.56s, pred=-1.05s
mobilenet_v2 36 node(s), actual=6.3s, pred=-0.70s
mobilenet_v2 34 node(s), actual=6.72s, pred=-0.31s
mobilenet_v2 32 node(s), actual=7.11s, pred=0.13s
mobilenet_v2 24 node(s), actual=9.32s, pred=2.66s
mobilenet_v2 22 node(s), actual=10.45s, pred=3.58s
lr prediction time, mean: 0.00s, std: 0.00s
lr: mae=23132.234/23132.234, mstd=22.369, n_test_samples=24
mobilenet_v2 1 node(s), actual=240.76s, pred=-22800.84s
mobilenet_v2 3 node(s), actual=80.37s, pred=-23031.94s
mobilenet_v2 5 node(s), actual=48.13s, pred=-23078.16s
mobilenet_v2 7 node(s), actual=34.19s, pred=-23097.97s
mobilenet_v2 20 node(s), actual=12.11s, pred=-23130.16s
mobilenet_v2 2 node(s), actual=119.78s, pred=-22974.16s
mobilenet_v2 4 node(s), actual=60.15s, pred=-23060.84s
mobilenet_v2 6 node(s), actual=40.36s, pred=-23089.72s
mobilenet_v2 8 node(s), actual=30.46s, pred=-23104.16s
mobilenet_v2 20 node(s), actual=11.97s, pred=-23130.16s
mobilenet_v2 18 node(s), actual=13.62s, pred=-23128.25s
mobilenet_v2 16 node(s), actual=15.68s, pred=-23125.84s
mobilenet_v2 14 node(s), actual=17.14s, pred=-23122.75s
mobilenet_v2 12 node(s), actual=20.51s, pred=-23118.62s
mobilenet_v2 30 node(s), actual=7.01s, pred=-23135.94s
mobilenet_v2 28 node(s), actual=7.64s, pred=-23135.12s
mobilenet_v2 26 node(s), actual=8.35s, pred=-23134.16s
mobilenet_v2 40 node(s), actual=6.28s, pred=-23138.84s
mobilenet_v2 38 node(s), actual=6.56s, pred=-23138.38s
mobilenet_v2 36 node(s), actual=6.3s, pred=-23137.88s
mobilenet_v2 34 node(s), actual=6.72s, pred=-23137.31s
mobilenet_v2 32 node(s), actual=7.11s, pred=-23136.66s
mobilenet_v2 24 node(s), actual=9.32s, pred=-23133.06s
mobilenet_v2 22 node(s), actual=10.45s, pred=-23131.75s
svr-default prediction time, mean: 0.00s, std: 0.00s
svr-default: mae=27.539/27.539, mstd=43.849, n_test_samples=24
mobilenet_v2 1 node(s), actual=240.76s, pred=24.66s
mobilenet_v2 3 node(s), actual=80.37s, pred=23.14s
mobilenet_v2 5 node(s), actual=48.13s, pred=22.80s
mobilenet_v2 7 node(s), actual=34.19s, pred=22.66s
mobilenet_v2 20 node(s), actual=12.11s, pred=22.43s
mobilenet_v2 2 node(s), actual=119.78s, pred=23.56s
mobilenet_v2 4 node(s), actual=60.15s, pred=22.93s
mobilenet_v2 6 node(s), actual=40.36s, pred=22.72s
mobilenet_v2 8 node(s), actual=30.46s, pred=22.61s
mobilenet_v2 20 node(s), actual=11.97s, pred=22.43s
mobilenet_v2 18 node(s), actual=13.62s, pred=22.44s
mobilenet_v2 16 node(s), actual=15.68s, pred=22.46s
mobilenet_v2 14 node(s), actual=17.14s, pred=22.48s
mobilenet_v2 12 node(s), actual=20.51s, pred=22.51s
mobilenet_v2 30 node(s), actual=7.01s, pred=22.38s
mobilenet_v2 28 node(s), actual=7.64s, pred=22.39s
mobilenet_v2 26 node(s), actual=8.35s, pred=22.40s
mobilenet_v2 40 node(s), actual=6.28s, pred=22.36s
mobilenet_v2 38 node(s), actual=6.56s, pred=22.37s
mobilenet_v2 36 node(s), actual=6.3s, pred=22.37s
mobilenet_v2 34 node(s), actual=6.72s, pred=22.38s
mobilenet_v2 32 node(s), actual=7.11s, pred=22.38s
mobilenet_v2 24 node(s), actual=9.32s, pred=22.41s
mobilenet_v2 22 node(s), actual=10.45s, pred=22.41s
poly2 prediction time, mean: 0.00s, std: 0.00s
poly2: mae=931.995/931.995, mstd=8.195, n_test_samples=24
mobilenet_v2 1 node(s), actual=240.76s, pred=-725.19s
mobilenet_v2 3 node(s), actual=80.37s, pred=-858.55s
mobilenet_v2 5 node(s), actual=48.13s, pred=-885.79s
mobilenet_v2 7 node(s), actual=34.19s, pred=-897.52s
mobilenet_v2 20 node(s), actual=12.11s, pred=-916.66s
mobilenet_v2 2 node(s), actual=119.78s, pred=-824.77s
mobilenet_v2 4 node(s), actual=60.15s, pred=-875.56s
mobilenet_v2 6 node(s), actual=40.36s, pred=-892.63s
mobilenet_v2 8 node(s), actual=30.46s, pred=-901.19s
mobilenet_v2 20 node(s), actual=11.97s, pred=-916.66s
mobilenet_v2 18 node(s), actual=13.62s, pred=-915.51s
mobilenet_v2 16 node(s), actual=15.68s, pred=-914.07s
mobilenet_v2 14 node(s), actual=17.14s, pred=-912.23s
mobilenet_v2 12 node(s), actual=20.51s, pred=-909.78s
mobilenet_v2 30 node(s), actual=7.01s, pred=-920.10s
mobilenet_v2 28 node(s), actual=7.64s, pred=-919.61s
mobilenet_v2 26 node(s), actual=8.35s, pred=-919.04s
mobilenet_v2 40 node(s), actual=6.28s, pred=-921.82s
mobilenet_v2 38 node(s), actual=6.56s, pred=-921.55s
mobilenet_v2 36 node(s), actual=6.3s, pred=-921.25s
mobilenet_v2 34 node(s), actual=6.72s, pred=-920.91s
mobilenet_v2 32 node(s), actual=7.11s, pred=-920.53s
mobilenet_v2 24 node(s), actual=9.32s, pred=-918.38s
mobilenet_v2 22 node(s), actual=10.45s, pred=-917.59s
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
mlp5 prediction time, mean: 0.00s, std: 0.00s
mlp5: mae=25.919/25.919, mstd=49.314, n_test_samples=24
mobilenet_v2 1 node(s), actual=240.76s, pred=12.34s
mobilenet_v2 3 node(s), actual=80.37s, pred=11.31s
mobilenet_v2 5 node(s), actual=48.13s, pred=11.10s
mobilenet_v2 7 node(s), actual=34.19s, pred=11.01s
mobilenet_v2 20 node(s), actual=12.11s, pred=10.87s
mobilenet_v2 2 node(s), actual=119.78s, pred=11.57s
mobilenet_v2 4 node(s), actual=60.15s, pred=11.18s
mobilenet_v2 6 node(s), actual=40.36s, pred=11.05s
mobilenet_v2 8 node(s), actual=30.46s, pred=10.99s
mobilenet_v2 20 node(s), actual=11.97s, pred=10.87s
mobilenet_v2 18 node(s), actual=13.62s, pred=10.88s
mobilenet_v2 16 node(s), actual=15.68s, pred=10.89s
mobilenet_v2 14 node(s), actual=17.14s, pred=10.90s
mobilenet_v2 12 node(s), actual=20.51s, pred=10.92s
mobilenet_v2 30 node(s), actual=7.01s, pred=10.84s
mobilenet_v2 28 node(s), actual=7.64s, pred=10.85s
mobilenet_v2 26 node(s), actual=8.35s, pred=10.85s
mobilenet_v2 40 node(s), actual=6.28s, pred=10.83s
mobilenet_v2 38 node(s), actual=6.56s, pred=10.83s
mobilenet_v2 36 node(s), actual=6.3s, pred=10.84s
mobilenet_v2 34 node(s), actual=6.72s, pred=10.84s
mobilenet_v2 32 node(s), actual=7.11s, pred=10.84s
mobilenet_v2 24 node(s), actual=9.32s, pred=10.86s
mobilenet_v2 22 node(s), actual=10.45s, pred=10.86s

## regnet_x_16gf 7
embedding generation time, mean: 1.66s, std: 1.46s
embedding generation time, mean: 2.26s, std: 0.21s
svr prediction time, mean: 0.00s, std: 0.00s
svr: mae=7.209/7.209, mstd=3.961, n_test_samples=14
regnet_x_16gf 20 node(s), actual=42.25s, pred=38.35s
regnet_x_16gf 18 node(s), actual=47.42s, pred=40.49s
regnet_x_16gf 16 node(s), actual=53.82s, pred=43.19s
regnet_x_16gf 14 node(s), actual=60.4s, pred=46.68s
regnet_x_16gf 30 node(s), actual=25.83s, pred=31.97s
regnet_x_16gf 28 node(s), actual=27.79s, pred=32.88s
regnet_x_16gf 26 node(s), actual=30.98s, pred=33.93s
regnet_x_16gf 40 node(s), actual=22.6s, pred=28.82s
regnet_x_16gf 38 node(s), actual=23.47s, pred=29.32s
regnet_x_16gf 36 node(s), actual=32.42s, pred=29.87s
regnet_x_16gf 34 node(s), actual=34.39s, pred=30.49s
regnet_x_16gf 32 node(s), actual=36.43s, pred=31.18s
regnet_x_16gf 24 node(s), actual=48.08s, pred=35.15s
regnet_x_16gf 22 node(s), actual=51.47s, pred=36.60s
lr prediction time, mean: 0.00s, std: 0.00s
lr: mae=7132.152/7132.152, mstd=7.862, n_test_samples=14
regnet_x_16gf 20 node(s), actual=42.25s, pred=7173.62s
regnet_x_16gf 18 node(s), actual=47.42s, pred=7175.53s
regnet_x_16gf 16 node(s), actual=53.82s, pred=7177.91s
regnet_x_16gf 14 node(s), actual=60.4s, pred=7180.97s
regnet_x_16gf 30 node(s), actual=25.83s, pred=7167.91s
regnet_x_16gf 28 node(s), actual=27.79s, pred=7168.73s
regnet_x_16gf 26 node(s), actual=30.98s, pred=7169.67s
regnet_x_16gf 40 node(s), actual=22.6s, pred=7165.05s
regnet_x_16gf 38 node(s), actual=23.47s, pred=7165.50s
regnet_x_16gf 36 node(s), actual=32.42s, pred=7166.00s
regnet_x_16gf 34 node(s), actual=34.39s, pred=7166.56s
regnet_x_16gf 32 node(s), actual=36.43s, pred=7167.20s
regnet_x_16gf 24 node(s), actual=48.08s, pred=7170.77s
regnet_x_16gf 22 node(s), actual=51.47s, pred=7172.06s
svr-default prediction time, mean: 0.00s, std: 0.00s
svr-default: mae=16.329/16.329, mstd=11.725, n_test_samples=14
regnet_x_16gf 20 node(s), actual=42.25s, pred=22.08s
regnet_x_16gf 18 node(s), actual=47.42s, pred=22.10s
regnet_x_16gf 16 node(s), actual=53.82s, pred=22.12s
regnet_x_16gf 14 node(s), actual=60.4s, pred=22.14s
regnet_x_16gf 30 node(s), actual=25.83s, pred=22.03s
regnet_x_16gf 28 node(s), actual=27.79s, pred=22.04s
regnet_x_16gf 26 node(s), actual=30.98s, pred=22.05s
regnet_x_16gf 40 node(s), actual=22.6s, pred=22.01s
regnet_x_16gf 38 node(s), actual=23.47s, pred=22.01s
regnet_x_16gf 36 node(s), actual=32.42s, pred=22.01s
regnet_x_16gf 34 node(s), actual=34.39s, pred=22.02s
regnet_x_16gf 32 node(s), actual=36.43s, pred=22.02s
regnet_x_16gf 24 node(s), actual=48.08s, pred=22.06s
regnet_x_16gf 22 node(s), actual=51.47s, pred=22.07s
poly2 prediction time, mean: 0.00s, std: 0.00s
poly2: mae=3154.057/3154.057, mstd=5.506, n_test_samples=14
regnet_x_16gf 20 node(s), actual=42.25s, pred=-3108.17s
regnet_x_16gf 18 node(s), actual=47.42s, pred=-3103.53s
regnet_x_16gf 16 node(s), actual=53.82s, pred=-3097.73s
regnet_x_16gf 14 node(s), actual=60.4s, pred=-3090.30s
regnet_x_16gf 30 node(s), actual=25.83s, pred=-3122.08s
regnet_x_16gf 28 node(s), actual=27.79s, pred=-3120.06s
regnet_x_16gf 26 node(s), actual=30.98s, pred=-3117.79s
regnet_x_16gf 40 node(s), actual=22.6s, pred=-3129.00s
regnet_x_16gf 38 node(s), actual=23.47s, pred=-3127.91s
regnet_x_16gf 36 node(s), actual=32.42s, pred=-3126.68s
regnet_x_16gf 34 node(s), actual=34.39s, pred=-3125.32s
regnet_x_16gf 32 node(s), actual=36.43s, pred=-3123.79s
regnet_x_16gf 24 node(s), actual=48.08s, pred=-3115.11s
regnet_x_16gf 22 node(s), actual=51.47s, pred=-3111.95s
/opt/homebrew/Caskroom/miniforge/base/envs/torch38/lib/python3.8/site-packages/sklearn/neural_network/_multilayer_perceptron.py:692: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (200) reached and the optimization hasn't converged yet.
  warnings.warn(
mlp5 prediction time, mean: 0.00s, std: 0.00s
mlp5: mae=31.317/31.317, mstd=11.752, n_test_samples=14
regnet_x_16gf 20 node(s), actual=42.25s, pred=7.07s
regnet_x_16gf 18 node(s), actual=47.42s, pred=7.08s
regnet_x_16gf 16 node(s), actual=53.82s, pred=7.08s
regnet_x_16gf 14 node(s), actual=60.4s, pred=7.09s
regnet_x_16gf 30 node(s), actual=25.83s, pred=7.06s
regnet_x_16gf 28 node(s), actual=27.79s, pred=7.06s
regnet_x_16gf 26 node(s), actual=30.98s, pred=7.06s
regnet_x_16gf 40 node(s), actual=22.6s, pred=7.05s
regnet_x_16gf 38 node(s), actual=23.47s, pred=7.05s
regnet_x_16gf 36 node(s), actual=32.42s, pred=7.06s
regnet_x_16gf 34 node(s), actual=34.39s, pred=7.06s
regnet_x_16gf 32 node(s), actual=36.43s, pred=7.06s
regnet_x_16gf 24 node(s), actual=48.08s, pred=7.07s
regnet_x_16gf 22 node(s), actual=51.47s, pred=7.07s

## efficientnet_b0 3
embedding generation time, mean: 0.92s, std: 0.02s
svr prediction time, mean: 0.00s, std: 0.00s
svr: mae=3.579/3.579, mstd=3.601, n_test_samples=15
efficientnet_b0 20 node(s), actual=22.62s, pred=16.78s
efficientnet_b0 18 node(s), actual=24.81s, pred=18.24s
efficientnet_b0 16 node(s), actual=27.95s, pred=20.06s
efficientnet_b0 14 node(s), actual=32.26s, pred=22.41s
efficientnet_b0 12 node(s), actual=37.11s, pred=25.55s
efficientnet_b0 30 node(s), actual=13.69s, pred=12.43s
efficientnet_b0 28 node(s), actual=14.32s, pred=13.05s
efficientnet_b0 26 node(s), actual=15.3s, pred=13.77s
efficientnet_b0 40 node(s), actual=11.64s, pred=10.26s
efficientnet_b0 38 node(s), actual=12.24s, pred=10.60s
efficientnet_b0 36 node(s), actual=10.98s, pred=10.98s
efficientnet_b0 34 node(s), actual=12.39s, pred=11.41s
efficientnet_b0 32 node(s), actual=12.93s, pred=11.88s
efficientnet_b0 24 node(s), actual=15.7s, pred=14.60s
efficientnet_b0 22 node(s), actual=17.36s, pred=15.59s
lr prediction time, mean: 0.00s, std: 0.00s
lr: mae=582.132/582.132, mstd=2.329, n_test_samples=15
efficientnet_b0 20 node(s), actual=22.62s, pred=603.01s
efficientnet_b0 18 node(s), actual=24.81s, pred=604.91s
efficientnet_b0 16 node(s), actual=27.95s, pred=607.29s
efficientnet_b0 14 node(s), actual=32.26s, pred=610.35s
efficientnet_b0 12 node(s), actual=37.11s, pred=614.43s
efficientnet_b0 30 node(s), actual=13.69s, pred=597.29s
efficientnet_b0 28 node(s), actual=14.32s, pred=598.11s
efficientnet_b0 26 node(s), actual=15.3s, pred=599.05s
efficientnet_b0 40 node(s), actual=11.64s, pred=594.43s
efficientnet_b0 38 node(s), actual=12.24s, pred=594.89s
efficientnet_b0 36 node(s), actual=10.98s, pred=595.39s
efficientnet_b0 34 node(s), actual=12.39s, pred=595.95s
efficientnet_b0 32 node(s), actual=12.93s, pred=596.58s
efficientnet_b0 24 node(s), actual=15.7s, pred=600.15s
efficientnet_b0 22 node(s), actual=17.36s, pred=601.45s
svr-default prediction time, mean: 0.00s, std: 0.00s
svr-default: mae=8.762/8.762, mstd=3.875, n_test_samples=15
efficientnet_b0 20 node(s), actual=22.62s, pred=24.17s
efficientnet_b0 18 node(s), actual=24.81s, pred=24.19s
efficientnet_b0 16 node(s), actual=27.95s, pred=24.21s
efficientnet_b0 14 node(s), actual=32.26s, pred=24.24s
efficientnet_b0 12 node(s), actual=37.11s, pred=24.27s
efficientnet_b0 30 node(s), actual=13.69s, pred=24.12s
efficientnet_b0 28 node(s), actual=14.32s, pred=24.13s
efficientnet_b0 26 node(s), actual=15.3s, pred=24.14s
efficientnet_b0 40 node(s), actual=11.64s, pred=24.09s
efficientnet_b0 38 node(s), actual=12.24s, pred=24.10s
efficientnet_b0 36 node(s), actual=10.98s, pred=24.10s
efficientnet_b0 34 node(s), actual=12.39s, pred=24.11s
efficientnet_b0 32 node(s), actual=12.93s, pred=24.11s
efficientnet_b0 24 node(s), actual=15.7s, pred=24.14s
efficientnet_b0 22 node(s), actual=17.36s, pred=24.16s
poly2 prediction time, mean: 0.00s, std: 0.00s
poly2: mae=4752.037/4752.037, mstd=1.460, n_test_samples=15
efficientnet_b0 20 node(s), actual=22.62s, pred=-4730.77s
efficientnet_b0 18 node(s), actual=24.81s, pred=-4728.52s
efficientnet_b0 16 node(s), actual=27.95s, pred=-4725.69s
efficientnet_b0 14 node(s), actual=32.26s, pred=-4722.05s
efficientnet_b0 12 node(s), actual=37.11s, pred=-4717.19s
efficientnet_b0 30 node(s), actual=13.69s, pred=-4737.56s
efficientnet_b0 28 node(s), actual=14.32s, pred=-4736.58s
efficientnet_b0 26 node(s), actual=15.3s, pred=-4735.46s
efficientnet_b0 40 node(s), actual=11.64s, pred=-4740.93s
efficientnet_b0 38 node(s), actual=12.24s, pred=-4740.40s
efficientnet_b0 36 node(s), actual=10.98s, pred=-4739.79s
efficientnet_b0 34 node(s), actual=12.39s, pred=-4739.14s
efficientnet_b0 32 node(s), actual=12.93s, pred=-4738.39s
efficientnet_b0 24 node(s), actual=15.7s, pred=-4734.16s
efficientnet_b0 22 node(s), actual=17.36s, pred=-4732.61s
mlp5 prediction time, mean: 0.00s, std: 0.00s
mlp5: mae=8.407/8.407, mstd=7.950, n_test_samples=15
efficientnet_b0 20 node(s), actual=22.62s, pred=10.35s
efficientnet_b0 18 node(s), actual=24.81s, pred=10.36s
efficientnet_b0 16 node(s), actual=27.95s, pred=10.36s
efficientnet_b0 14 node(s), actual=32.26s, pred=10.37s
efficientnet_b0 12 node(s), actual=37.11s, pred=10.38s
efficientnet_b0 30 node(s), actual=13.69s, pred=10.34s
efficientnet_b0 28 node(s), actual=14.32s, pred=10.34s
efficientnet_b0 26 node(s), actual=15.3s, pred=10.34s
efficientnet_b0 40 node(s), actual=11.64s, pred=10.33s
efficientnet_b0 38 node(s), actual=12.24s, pred=10.33s
efficientnet_b0 36 node(s), actual=10.98s, pred=10.33s
efficientnet_b0 34 node(s), actual=12.39s, pred=10.33s
efficientnet_b0 32 node(s), actual=12.93s, pred=10.33s
efficientnet_b0 24 node(s), actual=15.7s, pred=10.34s
efficientnet_b0 22 node(s), actual=17.36s, pred=10.35s



# average inference time - ~360 set
embedding generation time, mean: 1.56s, std: 1.38s
prediction time, mean: 0.00s, std: 0.00s

# number of parameters of architectures estimated with the ghn network
resnet18: 11173962 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
squeezenet1_0: 740554 parameters
squeezenet1_0: 740554 parameters
alexnet: 57044810 parameters
alexnet: 57044810 parameters
vgg16: 134301514 parameters
vgg16: 134301514 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
densenet161: 26482570 parameters
googlenet: 5610154 parameters
googlenet: 5610154 parameters
googlenet: 5610154 parameters
shufflenet_v2_x1_0: 1263854 parameters
shufflenet_v2_x1_0: 1263854 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_small: 1528106 parameters
mobilenet_v3_small: 1528106 parameters
resnext50_32x4d: 22992714 parameters
resnext50_32x4d: 22992714 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
squeezenet1_0: 740554 parameters
alexnet: 57044810 parameters
alexnet: 57044810 parameters
alexnet: 57044810 parameters
vgg16: 134301514 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
densenet161: 26482570 parameters
densenet161: 26482570 parameters
googlenet: 5610154 parameters
googlenet: 5610154 parameters
shufflenet_v2_x1_0: 1263854 parameters
shufflenet_v2_x1_0: 1263854 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_small: 1528106 parameters
mobilenet_v3_small: 1528106 parameters
resnext50_32x4d: 22992714 parameters
resnext50_32x4d: 22992714 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
googlenet: 5610154 parameters
mobilenet_v3_large: 4214842 parameters
resnext50_32x4d: 22992714 parameters
efficientnet_b0: 4020358 parameters
efficientnet_b2: 7715084 parameters
efficientnet_b4: 17566546 parameters
efficientnet_b7: 63812570 parameters
regnet_y_800mf: 5655362 parameters
regnet_y_8gf: 37384642 parameters
regnet_y_32gf: 141370900 parameters
regnet_x_1_6gf: 8286266 parameters
regnet_x_8gf: 37670858 parameters
regnet_x_32gf: 105315770 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_small: 1528106 parameters
wide_resnet50_2: 66847050 parameters
efficientnet_b1: 6525994 parameters
efficientnet_b3: 10711602 parameters
efficientnet_b6: 40758754 parameters
regnet_y_400mf: 3907554 parameters
regnet_y_1_6gf: 10322320 parameters
regnet_y_16gf: 80595390 parameters
regnet_x_400mf: 5098986 parameters
regnet_x_3_2gf: 14297642 parameters
regnet_x_16gf: 52250026 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
googlenet: 5610154 parameters
mobilenet_v3_large: 4214842 parameters
resnext50_32x4d: 22992714 parameters
efficientnet_b0: 4020358 parameters
efficientnet_b2: 7715084 parameters
efficientnet_b4: 17566546 parameters
efficientnet_b7: 63812570 parameters
regnet_y_800mf: 5655362 parameters
regnet_y_8gf: 37384642 parameters
regnet_y_32gf: 141370900 parameters
regnet_x_1_6gf: 8286266 parameters
regnet_x_8gf: 37670858 parameters
regnet_x_32gf: 105315770 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_small: 1528106 parameters
wide_resnet50_2: 66847050 parameters
efficientnet_b1: 6525994 parameters
efficientnet_b3: 10711602 parameters
efficientnet_b6: 40758754 parameters
regnet_y_400mf: 3907554 parameters
regnet_y_1_6gf: 10322320 parameters
regnet_y_16gf: 80595390 parameters
regnet_x_400mf: 5098986 parameters
regnet_x_3_2gf: 14297642 parameters
regnet_x_16gf: 52250026 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
googlenet: 5610154 parameters
mobilenet_v3_large: 4214842 parameters
resnext50_32x4d: 22992714 parameters
efficientnet_b0: 4020358 parameters
efficientnet_b2: 7715084 parameters
efficientnet_b4: 17566546 parameters
efficientnet_b7: 63812570 parameters
regnet_y_800mf: 5655362 parameters
regnet_y_8gf: 37384642 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_small: 1528106 parameters
wide_resnet50_2: 66847050 parameters
efficientnet_b1: 6525994 parameters
efficientnet_b3: 10711602 parameters
efficientnet_b6: 40758754 parameters
regnet_y_400mf: 3907554 parameters
regnet_y_1_6gf: 10322320 parameters
regnet_y_16gf: 80595390 parameters
regnet_x_400mf: 5098986 parameters
regnet_x_3_2gf: 14297642 parameters
regnet_x_16gf: 52250026 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
squeezenet1_0: 740554 parameters
squeezenet1_0: 740554 parameters
alexnet: 57044810 parameters
alexnet: 57044810 parameters
alexnet: 57044810 parameters
vgg16: 134301514 parameters
vgg16: 134301514 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
densenet161: 26482570 parameters
googlenet: 5610154 parameters
googlenet: 5610154 parameters
shufflenet_v2_x1_0: 1263854 parameters
shufflenet_v2_x1_0: 1263854 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_small: 1528106 parameters
mobilenet_v3_small: 1528106 parameters
resnext50_32x4d: 22992714 parameters
resnext50_32x4d: 22992714 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
squeezenet1_0: 740554 parameters
alexnet: 57044810 parameters
alexnet: 57044810 parameters
alexnet: 57044810 parameters
vgg16: 134301514 parameters
vgg16: 134301514 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
densenet161: 26482570 parameters
googlenet: 5610154 parameters
googlenet: 5610154 parameters
shufflenet_v2_x1_0: 1263854 parameters
shufflenet_v2_x1_0: 1263854 parameters
shufflenet_v2_x1_0: 1263854 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_large: 4214842 parameters
mobilenet_v3_small: 1528106 parameters
mobilenet_v3_small: 1528106 parameters
resnext50_32x4d: 22992714 parameters
resnext50_32x4d: 22992714 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
resnet18: 11173962 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_small: 1528106 parameters
wide_resnet50_2: 66847050 parameters
efficientnet_b1: 6525994 parameters
efficientnet_b3: 10711602 parameters
efficientnet_b6: 40758754 parameters
regnet_y_400mf: 3907554 parameters
regnet_y_1_6gf: 10322320 parameters
regnet_y_16gf: 80595390 parameters
regnet_x_400mf: 5098986 parameters
regnet_x_3_2gf: 14297642 parameters
regnet_x_16gf: 52250026 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
googlenet: 5610154 parameters
mobilenet_v3_large: 4214842 parameters
resnext50_32x4d: 22992714 parameters
efficientnet_b0: 4020358 parameters
efficientnet_b2: 7715084 parameters
efficientnet_b4: 17566546 parameters
efficientnet_b7: 63812570 parameters
regnet_y_800mf: 5655362 parameters
regnet_y_8gf: 37384642 parameters
regnet_y_32gf: 141370900 parameters
regnet_x_1_6gf: 8286266 parameters
regnet_x_8gf: 37670858 parameters
regnet_x_32gf: 105315770 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_small: 1528106 parameters
wide_resnet50_2: 66847050 parameters
efficientnet_b1: 6525994 parameters
efficientnet_b3: 10711602 parameters
efficientnet_b6: 40758754 parameters
regnet_y_400mf: 3907554 parameters
regnet_y_1_6gf: 10322320 parameters
regnet_y_16gf: 80595390 parameters
regnet_x_400mf: 5098986 parameters
regnet_x_3_2gf: 14297642 parameters
regnet_x_16gf: 52250026 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
googlenet: 5610154 parameters
mobilenet_v3_large: 4214842 parameters
resnext50_32x4d: 22992714 parameters
efficientnet_b0: 4020358 parameters
efficientnet_b2: 7715084 parameters
efficientnet_b4: 17566546 parameters
efficientnet_b7: 63812570 parameters
regnet_y_800mf: 5655362 parameters
regnet_y_8gf: 37384642 parameters
regnet_y_32gf: 141370900 parameters
regnet_x_1_6gf: 8286266 parameters
regnet_x_8gf: 37670858 parameters
regnet_x_32gf: 105315770 parameters
vgg16: 134301514 parameters
densenet161: 26482570 parameters
mobilenet_v2: 2236682 parameters
mobilenet_v3_small: 1528106 parameters
wide_resnet50_2: 66847050 parameters
efficientnet_b1: 6525994 parameters
efficientnet_b3: 10711602 parameters
efficientnet_b6: 40758754 parameters
regnet_y_400mf: 3907554 parameters
regnet_y_1_6gf: 10322320 parameters
resnet18: 11173962 parameters
squeezenet1_0: 740554 parameters
googlenet: 5610154 parameters
mobilenet_v3_large: 4214842 parameters
resnext50_32x4d: 22992714 parameters
efficientnet_b0: 4020358 parameters
efficientnet_b2: 7715084 parameters
efficientnet_b4: 17566546 parameters
efficientnet_b7: 63812570 parameters
regnet_y_800mf: 5655362 parameters
regnet_y_8gf: 37384642 parameters
regnet_y_32gf: 141370900 parameters
regnet_x_1_6gf: 8286266 parameters
regnet_x_8gf: 37670858 parameters
regnet_x_32gf: 105315770 parameters

# model names of architectures with the full inference pipeline: 31!
{'alexnet',
 'densenet161',
 'efficientnet_b0',
 'efficientnet_b1',
 'efficientnet_b2',
 'efficientnet_b3',
 'efficientnet_b4',
 'efficientnet_b6',
 'efficientnet_b7',
 'googlenet',
 'mobilenet_v2',
 'mobilenet_v3_large',
 'mobilenet_v3_small',
 'regnet_x_16gf',
 'regnet_x_1_6gf',
 'regnet_x_32gf',
 'regnet_x_3_2gf',
 'regnet_x_400mf',
 'regnet_x_8gf',
 'regnet_y_16gf',
 'regnet_y_1_6gf',
 'regnet_y_32gf',
 'regnet_y_400mf',
 'regnet_y_800mf',
 'regnet_y_8gf',
 'resnet18',
 'resnext50_32x4d',
 'shufflenet_v2_x1_0',
 'squeezenet1_0',
 'vgg16',
 'wide_resnet50_2'}

# n_layers - ~360 samples, 50-50 train-test split, 1-30 nodes, 31 unique architectures
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 23.468 (167 test samples)
resnet18 6 node(s), actual=40.36s, pred=41.29081344604492s
resnet18 14 node(s), actual=17.42s, pred=25.850934982299805s
squeezenet1_0 1 node(s), actual=60.3s, pred=304.15924072265625s
squeezenet1_0 8 node(s), actual=8.82s, pred=33.91545486450195s
squeezenet1_0 16 node(s), actual=4.75s, pred=24.153881072998047s
alexnet 2 node(s), actual=94.59s, pred=115.33106994628906s
alexnet 10 node(s), actual=21.86s, pred=32.62797927856445s
alexnet 18 node(s), actual=13.38s, pred=26.6553897857666s
vgg16 4 node(s), actual=166.72s, pred=57.24852752685547s
vgg16 12 node(s), actual=59.3s, pred=28.643016815185547s
vgg16 20 node(s), actual=37.52s, pred=24.007532119750977s
densenet161 4 node(s), actual=151.04s, pred=144.1874237060547s
densenet161 8 node(s), actual=77.25s, pred=96.12054443359375s
googlenet 3 node(s), actual=52.03s, pred=81.48042297363281s
googlenet 7 node(s), actual=23.56s, pred=36.364723205566406s
shufflenet_v2_x1_0 2 node(s), actual=97.55s, pred=134.83627319335938s
shufflenet_v2_x1_0 6 node(s), actual=32.56s, pred=42.31681823730469s
mobilenet_v2 1 node(s), actual=240.76s, pred=337.1175537109375s
mobilenet_v2 5 node(s), actual=48.13s, pred=49.2802734375s
mobilenet_v2 20 node(s), actual=12.11s, pred=18.515838623046875s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=63.77587890625s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=34.038185119628906s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=61.16351318359375s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=32.9820671081543s
resnext50_32x4d 4 node(s), actual=118.47s, pred=59.99726486206055s
resnext50_32x4d 8 node(s), actual=60.59s, pred=32.68040466308594s
resnet18 4 node(s), actual=58.88s, pred=57.22395706176758s
resnet18 12 node(s), actual=20.55s, pred=27.619369506835938s
resnet18 20 node(s), actual=13.22s, pred=22.784069061279297s
squeezenet1_0 6 node(s), actual=11.77s, pred=41.12995147705078s
squeezenet1_0 14 node(s), actual=5.39s, pred=25.47049903869629s
alexnet 1 node(s), actual=182.95s, pred=291.98907470703125s
alexnet 8 node(s), actual=26.3s, pred=36.27027130126953s
alexnet 16 node(s), actual=14.42s, pred=27.546199798583984s
vgg16 2 node(s), actual=318.45s, pred=117.11955261230469s
vgg16 10 node(s), actual=69.62s, pred=31.09646224975586s
vgg16 18 node(s), actual=41.38s, pred=24.754981994628906s
densenet161 3 node(s), actual=197.37s, pred=179.05914306640625s
densenet161 7 node(s), actual=87.5s, pred=102.67568969726562s
googlenet 2 node(s), actual=77.18s, pred=130.649658203125s
googlenet 6 node(s), actual=26.82s, pred=41.35798263549805s
shufflenet_v2_x1_0 1 node(s), actual=191.7s, pred=341.4665222167969s
shufflenet_v2_x1_0 5 node(s), actual=39.84s, pred=49.94033432006836s
shufflenet_v2_x1_0 20 node(s), actual=10.06s, pred=18.484233856201172s
mobilenet_v2 4 node(s), actual=60.15s, pred=61.16351318359375s
mobilenet_v2 8 node(s), actual=30.46s, pred=32.9820671081543s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=86.42813873291016s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=37.97486877441406s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=82.77826690673828s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=36.69642639160156s
resnext50_32x4d 3 node(s), actual=159.15s, pred=81.03562927246094s
resnext50_32x4d 7 node(s), actual=68.27s, pred=36.27125549316406s
resnet18 18 node(s), actual=13.35s, pred=23.564821243286133s
resnet18 20 node(s), actual=12.56s, pred=22.784069061279297s
resnet18 20 node(s), actual=12.57s, pred=22.784069061279297s
vgg16 20 node(s), actual=34.17s, pred=24.007532119750977s
densenet161 20 node(s), actual=31.07s, pred=69.72305297851562s
mobilenet_v2 20 node(s), actual=11.97s, pred=18.515838623046875s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=18.515838623046875s
wide_resnet50_2 20 node(s), actual=49.33s, pred=18.732929229736328s
efficientnet_b1 20 node(s), actual=32.07s, pred=32.42153549194336s
efficientnet_b3 20 node(s), actual=44.87s, pred=39.890777587890625s
efficientnet_b6 20 node(s), actual=124.97s, pred=122.95964050292969s
regnet_y_400mf 20 node(s), actual=8.16s, pred=21.948280334472656s
regnet_y_1_6gf 20 node(s), actual=14.48s, pred=44.87567138671875s
regnet_y_16gf 20 node(s), actual=56.21s, pred=24.52048110961914s
regnet_x_400mf 20 node(s), actual=7.71s, pred=20.195110321044922s
regnet_x_3_2gf 20 node(s), actual=15.42s, pred=22.027925491333008s
regnet_x_16gf 20 node(s), actual=42.25s, pred=20.195110321044922s
resnet18 18 node(s), actual=14.01s, pred=23.564821243286133s
squeezenet1_0 18 node(s), actual=4.06s, pred=23.14779281616211s
googlenet 18 node(s), actual=9.46s, pred=19.635696411132812s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=19.716121673583984s
resnext50_32x4d 18 node(s), actual=27.21s, pred=19.703250885009766s
efficientnet_b0 18 node(s), actual=24.81s, pred=22.652830123901367s
efficientnet_b2 18 node(s), actual=38.01s, pred=33.90163803100586s
efficientnet_b4 18 node(s), actual=75.55s, pred=61.42138671875s
efficientnet_b7 18 node(s), actual=201.01s, pred=193.64056396484375s
regnet_y_800mf 18 node(s), actual=9.66s, pred=21.268535614013672s
regnet_y_8gf 18 node(s), actual=34.78s, pred=24.43622589111328s
regnet_y_32gf 18 node(s), actual=110.62s, pred=29.200334548950195s
regnet_x_1_6gf 18 node(s), actual=12.01s, pred=19.87347412109375s
regnet_x_8gf 18 node(s), actual=29.54s, pred=21.94386863708496s
regnet_x_32gf 18 node(s), actual=88.46s, pred=21.94386863708496s
vgg16 16 node(s), actual=43.1s, pred=25.70343017578125s
densenet161 16 node(s), actual=39.36s, pred=73.99541473388672s
mobilenet_v2 16 node(s), actual=15.68s, pred=20.799652099609375s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=20.799652099609375s
wide_resnet50_2 16 node(s), actual=62.55s, pred=20.930286407470703s
efficientnet_b1 16 node(s), actual=40.15s, pred=35.765907287597656s
efficientnet_b3 16 node(s), actual=58.4s, pred=43.47723388671875s
efficientnet_b6 16 node(s), actual=154.52s, pred=128.06201171875s
regnet_y_400mf 16 node(s), actual=10.44s, pred=24.78542709350586s
regnet_y_1_6gf 16 node(s), actual=18.47s, pred=48.6004638671875s
regnet_y_16gf 16 node(s), actual=73.99s, pred=27.519023895263672s
regnet_x_400mf 16 node(s), actual=9.89s, pred=22.882400512695312s
regnet_x_3_2gf 16 node(s), actual=18.54s, pred=24.87084197998047s
regnet_x_16gf 16 node(s), actual=53.82s, pred=22.882400512695312s
resnet18 14 node(s), actual=17.78s, pred=25.850934982299805s
squeezenet1_0 14 node(s), actual=5.2s, pred=25.47049903869629s
googlenet 14 node(s), actual=11.79s, pred=22.49271011352539s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=22.851268768310547s
resnext50_32x4d 14 node(s), actual=34.45s, pred=22.530986785888672s
efficientnet_b0 14 node(s), actual=32.26s, pred=26.24176788330078s
efficientnet_b2 14 node(s), actual=50.23s, pred=38.18590545654297s
efficientnet_b4 14 node(s), actual=95.7s, pred=66.62787628173828s
efficientnet_b7 14 node(s), actual=250.51s, pred=201.15992736816406s
regnet_y_800mf 14 node(s), actual=12.36s, pred=24.703765869140625s
regnet_y_8gf 14 node(s), actual=44.72s, pred=28.178863525390625s
regnet_y_32gf 14 node(s), actual=139.55s, pred=33.25038146972656s
regnet_x_1_6gf 14 node(s), actual=14.81s, pred=23.05984878540039s
regnet_x_8gf 14 node(s), actual=37.14s, pred=25.459613800048828s
regnet_x_32gf 14 node(s), actual=113.57s, pred=25.459613800048828s
vgg16 12 node(s), actual=56.64s, pred=28.643016815185547s
densenet161 12 node(s), actual=50.84s, pred=81.2291030883789s
mobilenet_v2 12 node(s), actual=20.51s, pred=24.71910285949707s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=24.71910285949707s
wide_resnet50_2 12 node(s), actual=82.99s, pred=24.70563507080078s
efficientnet_b1 12 node(s), actual=56.88s, pred=41.45294952392578s
efficientnet_b3 12 node(s), actual=72.54s, pred=49.567752838134766s
efficientnet_b6 12 node(s), actual=199.31s, pred=136.6790313720703s
regnet_y_400mf 12 node(s), actual=13.67s, pred=29.627099990844727s
regnet_y_1_6gf 12 node(s), actual=23.7s, pred=54.92153549194336s
resnet18 30 node(s), actual=8.38s, pred=20.502120971679688s
squeezenet1_0 30 node(s), actual=2.11s, pred=20.033855438232422s
googlenet 30 node(s), actual=5.59s, pred=15.773734092712402s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=15.464776039123535s
resnext50_32x4d 30 node(s), actual=15.15s, pred=15.882275581359863s
efficientnet_b0 30 node(s), actual=13.69s, pred=17.766176223754883s
efficientnet_b2 30 node(s), actual=21.43s, pred=28.041528701782227s
efficientnet_b4 30 node(s), actual=39.86s, pred=54.27016830444336s
efficientnet_b7 30 node(s), actual=108.38s, pred=183.25131225585938s
regnet_y_800mf 30 node(s), actual=5.59s, pred=16.597064971923828s
regnet_y_8gf 30 node(s), actual=19.85s, pred=19.33438491821289s
regnet_y_32gf 30 node(s), actual=60.25s, pred=23.668123245239258s
regnet_x_1_6gf 30 node(s), actual=6.95s, pred=15.550398826599121s
regnet_x_8gf 30 node(s), actual=15.92s, pred=17.159683227539062s
regnet_x_32gf 30 node(s), actual=50.37s, pred=17.159683227539062s
vgg16 28 node(s), actual=22.52s, pred=22.131671905517578s
densenet161 28 node(s), actual=20.48s, pred=64.90267181396484s
mobilenet_v2 28 node(s), actual=7.64s, pred=15.968072891235352s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=15.968072891235352s
wide_resnet50_2 28 node(s), actual=32.54s, pred=16.283973693847656s
efficientnet_b1 28 node(s), actual=21.65s, pred=28.661705017089844s
efficientnet_b3 28 node(s), actual=29.43s, pred=35.85428237915039s
efficientnet_b6 28 node(s), actual=78.8s, pred=117.19068908691406s
regnet_y_400mf 28 node(s), actual=5.21s, pred=18.768131256103516s
regnet_y_1_6gf 28 node(s), actual=9.58s, pred=40.68107986450195s
regnet_y_16gf 28 node(s), actual=38.5s, pred=21.15589141845703s
regnet_x_400mf 28 node(s), actual=4.91s, pred=17.186233520507812s
regnet_x_3_2gf 28 node(s), actual=9.92s, pred=18.841190338134766s
regnet_x_16gf 28 node(s), actual=27.79s, pred=17.186233520507812s
resnet18 26 node(s), actual=9.27s, pred=21.194623947143555s
squeezenet1_0 26 node(s), actual=2.4s, pred=20.738182067871094s
googlenet 26 node(s), actual=6.23s, pred=16.650680541992188s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=16.43157958984375s
resnext50_32x4d 26 node(s), actual=17.56s, pred=16.74976348876953s
efficientnet_b0 26 node(s), actual=15.3s, pred=18.879589080810547s
efficientnet_b2 26 node(s), actual=24.2s, pred=29.379589080810547s
efficientnet_b4 26 node(s), actual=46.7s, pred=55.90617370605469s
efficientnet_b7 26 node(s), actual=125.82s, pred=185.6345672607422s
regnet_y_800mf 26 node(s), actual=6.1s, pred=17.660823822021484s
regnet_y_8gf 26 node(s), actual=22.94s, pred=20.497455596923828s
regnet_y_32gf 26 node(s), actual=72.23s, pred=24.930511474609375s
regnet_x_1_6gf 26 node(s), actual=7.98s, pred=16.533756256103516s
regnet_x_8gf 26 node(s), actual=18.4s, pred=18.24945068359375s
regnet_x_32gf 26 node(s), actual=57.85s, pred=18.24945068359375s

# n_params - same
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 41.055 (167 test samples)
resnet18 6 node(s), actual=40.36s, pred=0.9339518547058105s
resnet18 14 node(s), actual=17.42s, pred=0.9339518547058105s
squeezenet1_0 1 node(s), actual=60.3s, pred=0.004096630495041609s
squeezenet1_0 8 node(s), actual=8.82s, pred=0.004096630495041609s
squeezenet1_0 16 node(s), actual=4.75s, pred=0.004096630495041609s
alexnet 2 node(s), actual=94.59s, pred=24.307796478271484s
alexnet 10 node(s), actual=21.86s, pred=24.307796478271484s
alexnet 18 node(s), actual=13.38s, pred=24.307796478271484s
vgg16 4 node(s), actual=166.72s, pred=134.73336791992188s
vgg16 12 node(s), actual=59.3s, pred=134.73336791992188s
vgg16 20 node(s), actual=37.52s, pred=134.73336791992188s
densenet161 4 node(s), actual=151.04s, pred=5.243380069732666s
densenet161 8 node(s), actual=77.25s, pred=5.243380069732666s
googlenet 3 node(s), actual=52.03s, pred=0.23510557413101196s
googlenet 7 node(s), actual=23.56s, pred=0.23510557413101196s
shufflenet_v2_x1_0 2 node(s), actual=97.55s, pred=0.011931831948459148s
shufflenet_v2_x1_0 6 node(s), actual=32.56s, pred=0.011931831948459148s
mobilenet_v2 1 node(s), actual=240.76s, pred=0.03736988827586174s
mobilenet_v2 5 node(s), actual=48.13s, pred=0.03736988827586174s
mobilenet_v2 20 node(s), actual=12.11s, pred=0.03736988827586174s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=0.13270153105258942s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=0.13270153105258942s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=0.017442965880036354s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=0.017442965880036354s
resnext50_32x4d 4 node(s), actual=118.47s, pred=3.9516994953155518s
resnext50_32x4d 8 node(s), actual=60.59s, pred=3.9516994953155518s
resnet18 4 node(s), actual=58.88s, pred=0.9339518547058105s
resnet18 12 node(s), actual=20.55s, pred=0.9339518547058105s
resnet18 20 node(s), actual=13.22s, pred=0.9339518547058105s
squeezenet1_0 6 node(s), actual=11.77s, pred=0.004096630495041609s
squeezenet1_0 14 node(s), actual=5.39s, pred=0.004096630495041609s
alexnet 1 node(s), actual=182.95s, pred=24.307796478271484s
alexnet 8 node(s), actual=26.3s, pred=24.307796478271484s
alexnet 16 node(s), actual=14.42s, pred=24.307796478271484s
vgg16 2 node(s), actual=318.45s, pred=134.73336791992188s
vgg16 10 node(s), actual=69.62s, pred=134.73336791992188s
vgg16 18 node(s), actual=41.38s, pred=134.73336791992188s
densenet161 3 node(s), actual=197.37s, pred=5.243380069732666s
densenet161 7 node(s), actual=87.5s, pred=5.243380069732666s
googlenet 2 node(s), actual=77.18s, pred=0.23510557413101196s
googlenet 6 node(s), actual=26.82s, pred=0.23510557413101196s
shufflenet_v2_x1_0 1 node(s), actual=191.7s, pred=0.011931831948459148s
shufflenet_v2_x1_0 5 node(s), actual=39.84s, pred=0.011931831948459148s
shufflenet_v2_x1_0 20 node(s), actual=10.06s, pred=0.011931831948459148s
mobilenet_v2 4 node(s), actual=60.15s, pred=0.03736988827586174s
mobilenet_v2 8 node(s), actual=30.46s, pred=0.03736988827586174s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=0.13270153105258942s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=0.13270153105258942s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=0.017442965880036354s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=0.017442965880036354s
resnext50_32x4d 3 node(s), actual=159.15s, pred=3.9516994953155518s
resnext50_32x4d 7 node(s), actual=68.27s, pred=3.9516994953155518s
resnet18 18 node(s), actual=13.35s, pred=0.9339518547058105s
resnet18 20 node(s), actual=12.56s, pred=0.9339518547058105s
resnet18 20 node(s), actual=12.57s, pred=0.9339518547058105s
vgg16 20 node(s), actual=34.17s, pred=134.73336791992188s
densenet161 20 node(s), actual=31.07s, pred=5.243380069732666s
mobilenet_v2 20 node(s), actual=11.97s, pred=0.03736988827586174s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=0.017442965880036354s
wide_resnet50_2 20 node(s), actual=49.33s, pred=33.38701629638672s
efficientnet_b1 20 node(s), actual=32.07s, pred=0.3181315064430237s
efficientnet_b3 20 node(s), actual=44.87s, pred=0.8570816516876221s
efficientnet_b6 20 node(s), actual=124.97s, pred=12.409523963928223s
regnet_y_400mf 20 node(s), actual=8.16s, pred=0.11405735462903976s
regnet_y_1_6gf 20 node(s), actual=14.48s, pred=0.7959173321723938s
regnet_y_16gf 20 node(s), actual=56.21s, pred=48.52145004272461s
regnet_x_400mf 20 node(s), actual=7.71s, pred=0.19421419501304626s
regnet_x_3_2gf 20 node(s), actual=15.42s, pred=1.5270110368728638s
regnet_x_16gf 20 node(s), actual=42.25s, pred=20.393245697021484s
resnet18 18 node(s), actual=14.01s, pred=0.9339518547058105s
squeezenet1_0 18 node(s), actual=4.06s, pred=0.004096630495041609s
googlenet 18 node(s), actual=9.46s, pred=0.23510557413101196s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=0.13270153105258942s
resnext50_32x4d 18 node(s), actual=27.21s, pred=3.9516994953155518s
efficientnet_b0 18 node(s), actual=24.81s, pred=0.12073767930269241s
efficientnet_b2 18 node(s), actual=38.01s, pred=0.4446257948875427s
efficientnet_b4 18 node(s), actual=75.55s, pred=2.3050804138183594s
efficientnet_b7 18 node(s), actual=201.01s, pred=30.41765785217285s
regnet_y_800mf 18 node(s), actual=9.66s, pred=0.23890991508960724s
regnet_y_8gf 18 node(s), actual=34.78s, pred=10.439982414245605s
regnet_y_32gf 18 node(s), actual=110.62s, pred=149.29090881347656s
regnet_x_1_6gf 18 node(s), actual=12.01s, pred=0.5128980875015259s
regnet_x_8gf 18 node(s), actual=29.54s, pred=10.60045051574707s
regnet_x_32gf 18 node(s), actual=88.46s, pred=82.85144805908203s
vgg16 16 node(s), actual=43.1s, pred=134.73336791992188s
densenet161 16 node(s), actual=39.36s, pred=5.243380069732666s
mobilenet_v2 16 node(s), actual=15.68s, pred=0.03736988827586174s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=0.017442965880036354s
wide_resnet50_2 16 node(s), actual=62.55s, pred=33.38701629638672s
efficientnet_b1 16 node(s), actual=40.15s, pred=0.3181315064430237s
efficientnet_b3 16 node(s), actual=58.4s, pred=0.8570816516876221s
efficientnet_b6 16 node(s), actual=154.52s, pred=12.409523963928223s
regnet_y_400mf 16 node(s), actual=10.44s, pred=0.11405735462903976s
regnet_y_1_6gf 16 node(s), actual=18.47s, pred=0.7959173321723938s
regnet_y_16gf 16 node(s), actual=73.99s, pred=48.52145004272461s
regnet_x_400mf 16 node(s), actual=9.89s, pred=0.19421419501304626s
regnet_x_3_2gf 16 node(s), actual=18.54s, pred=1.5270110368728638s
regnet_x_16gf 16 node(s), actual=53.82s, pred=20.393245697021484s
resnet18 14 node(s), actual=17.78s, pred=0.9339518547058105s
squeezenet1_0 14 node(s), actual=5.2s, pred=0.004096630495041609s
googlenet 14 node(s), actual=11.79s, pred=0.23510557413101196s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=0.13270153105258942s
resnext50_32x4d 14 node(s), actual=34.45s, pred=3.9516994953155518s
efficientnet_b0 14 node(s), actual=32.26s, pred=0.12073767930269241s
efficientnet_b2 14 node(s), actual=50.23s, pred=0.4446257948875427s
efficientnet_b4 14 node(s), actual=95.7s, pred=2.3050804138183594s
efficientnet_b7 14 node(s), actual=250.51s, pred=30.41765785217285s
regnet_y_800mf 14 node(s), actual=12.36s, pred=0.23890991508960724s
regnet_y_8gf 14 node(s), actual=44.72s, pred=10.439982414245605s
regnet_y_32gf 14 node(s), actual=139.55s, pred=149.29090881347656s
regnet_x_1_6gf 14 node(s), actual=14.81s, pred=0.5128980875015259s
regnet_x_8gf 14 node(s), actual=37.14s, pred=10.60045051574707s
regnet_x_32gf 14 node(s), actual=113.57s, pred=82.85144805908203s
vgg16 12 node(s), actual=56.64s, pred=134.73336791992188s
densenet161 12 node(s), actual=50.84s, pred=5.243380069732666s
mobilenet_v2 12 node(s), actual=20.51s, pred=0.03736988827586174s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=0.017442965880036354s
wide_resnet50_2 12 node(s), actual=82.99s, pred=33.38701629638672s
efficientnet_b1 12 node(s), actual=56.88s, pred=0.3181315064430237s
efficientnet_b3 12 node(s), actual=72.54s, pred=0.8570816516876221s
efficientnet_b6 12 node(s), actual=199.31s, pred=12.409523963928223s
regnet_y_400mf 12 node(s), actual=13.67s, pred=0.11405735462903976s
regnet_y_1_6gf 12 node(s), actual=23.7s, pred=0.7959173321723938s
resnet18 30 node(s), actual=8.38s, pred=0.9339518547058105s
squeezenet1_0 30 node(s), actual=2.11s, pred=0.004096630495041609s
googlenet 30 node(s), actual=5.59s, pred=0.23510557413101196s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=0.13270153105258942s
resnext50_32x4d 30 node(s), actual=15.15s, pred=3.9516994953155518s
efficientnet_b0 30 node(s), actual=13.69s, pred=0.12073767930269241s
efficientnet_b2 30 node(s), actual=21.43s, pred=0.4446257948875427s
efficientnet_b4 30 node(s), actual=39.86s, pred=2.3050804138183594s
efficientnet_b7 30 node(s), actual=108.38s, pred=30.41765785217285s
regnet_y_800mf 30 node(s), actual=5.59s, pred=0.23890991508960724s
regnet_y_8gf 30 node(s), actual=19.85s, pred=10.439982414245605s
regnet_y_32gf 30 node(s), actual=60.25s, pred=149.29090881347656s
regnet_x_1_6gf 30 node(s), actual=6.95s, pred=0.5128980875015259s
regnet_x_8gf 30 node(s), actual=15.92s, pred=10.60045051574707s
regnet_x_32gf 30 node(s), actual=50.37s, pred=82.85144805908203s
vgg16 28 node(s), actual=22.52s, pred=134.73336791992188s
densenet161 28 node(s), actual=20.48s, pred=5.243380069732666s
mobilenet_v2 28 node(s), actual=7.64s, pred=0.03736988827586174s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=0.017442965880036354s
wide_resnet50_2 28 node(s), actual=32.54s, pred=33.38701629638672s
efficientnet_b1 28 node(s), actual=21.65s, pred=0.3181315064430237s
efficientnet_b3 28 node(s), actual=29.43s, pred=0.8570816516876221s
efficientnet_b6 28 node(s), actual=78.8s, pred=12.409523963928223s
regnet_y_400mf 28 node(s), actual=5.21s, pred=0.11405735462903976s
regnet_y_1_6gf 28 node(s), actual=9.58s, pred=0.7959173321723938s
regnet_y_16gf 28 node(s), actual=38.5s, pred=48.52145004272461s
regnet_x_400mf 28 node(s), actual=4.91s, pred=0.19421419501304626s
regnet_x_3_2gf 28 node(s), actual=9.92s, pred=1.5270110368728638s
regnet_x_16gf 28 node(s), actual=27.79s, pred=20.393245697021484s
resnet18 26 node(s), actual=9.27s, pred=0.9339518547058105s
squeezenet1_0 26 node(s), actual=2.4s, pred=0.004096630495041609s
googlenet 26 node(s), actual=6.23s, pred=0.23510557413101196s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=0.13270153105258942s
resnext50_32x4d 26 node(s), actual=17.56s, pred=3.9516994953155518s
efficientnet_b0 26 node(s), actual=15.3s, pred=0.12073767930269241s
efficientnet_b2 26 node(s), actual=24.2s, pred=0.4446257948875427s
efficientnet_b4 26 node(s), actual=46.7s, pred=2.3050804138183594s
efficientnet_b7 26 node(s), actual=125.82s, pred=30.41765785217285s
regnet_y_800mf 26 node(s), actual=6.1s, pred=0.23890991508960724s
regnet_y_8gf 26 node(s), actual=22.94s, pred=10.439982414245605s
regnet_y_32gf 26 node(s), actual=72.23s, pred=149.29090881347656s
regnet_x_1_6gf 26 node(s), actual=7.98s, pred=0.5128980875015259s
regnet_x_8gf 26 node(s), actual=18.4s, pred=10.60045051574707s
regnet_x_32gf 26 node(s), actual=57.85s, pred=82.85144805908203s

# ppuda - same
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 1.108 (167 test samples)
resnet18 6 node(s), actual=40.36s, pred=39.88671875s
resnet18 14 node(s), actual=17.42s, pred=17.667970657348633s
squeezenet1_0 1 node(s), actual=60.3s, pred=57.583984375s
squeezenet1_0 8 node(s), actual=8.82s, pred=8.264650344848633s
squeezenet1_0 16 node(s), actual=4.75s, pred=4.375001430511475s
alexnet 2 node(s), actual=94.59s, pred=94.21484375s
alexnet 10 node(s), actual=21.86s, pred=21.660158157348633s
alexnet 18 node(s), actual=13.38s, pred=13.480470657348633s
vgg16 4 node(s), actual=166.72s, pred=163.625s
vgg16 12 node(s), actual=59.3s, pred=57.29296875s
vgg16 20 node(s), actual=37.52s, pred=35.984375s
densenet161 4 node(s), actual=151.04s, pred=148.6484375s
densenet161 8 node(s), actual=77.25s, pred=74.818359375s
googlenet 3 node(s), actual=52.03s, pred=52.73828125s
googlenet 7 node(s), actual=23.56s, pred=23.023439407348633s
shufflenet_v2_x1_0 2 node(s), actual=97.55s, pred=95.79296875s
shufflenet_v2_x1_0 6 node(s), actual=32.56s, pred=32.71875s
mobilenet_v2 1 node(s), actual=240.76s, pred=237.375s
mobilenet_v2 5 node(s), actual=48.13s, pred=47.97265625s
mobilenet_v2 20 node(s), actual=12.11s, pred=11.560548782348633s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=68.75s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=34.353515625s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=39.37109375s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=19.486330032348633s
resnext50_32x4d 4 node(s), actual=118.47s, pred=117.19921875s
resnext50_32x4d 8 node(s), actual=60.59s, pred=58.91015625s
resnet18 4 node(s), actual=58.88s, pred=59.24609375s
resnet18 12 node(s), actual=20.55s, pred=20.445314407348633s
resnet18 20 node(s), actual=13.22s, pred=12.644533157348633s
squeezenet1_0 6 node(s), actual=11.77s, pred=10.832033157348633s
squeezenet1_0 14 node(s), actual=5.39s, pred=4.934571743011475s
alexnet 1 node(s), actual=182.95s, pred=182.07421875s
alexnet 8 node(s), actual=26.3s, pred=26.250001907348633s
alexnet 16 node(s), actual=14.42s, pred=14.757814407348633s
vgg16 2 node(s), actual=318.45s, pred=322.51171875s
vgg16 10 node(s), actual=69.62s, pred=67.9609375s
vgg16 18 node(s), actual=41.38s, pred=39.546875s
densenet161 3 node(s), actual=197.37s, pred=197.76953125s
densenet161 7 node(s), actual=87.5s, pred=85.375s
googlenet 2 node(s), actual=77.18s, pred=78.359375s
googlenet 6 node(s), actual=26.82s, pred=26.761720657348633s
shufflenet_v2_x1_0 1 node(s), actual=191.7s, pred=187.7734375s
shufflenet_v2_x1_0 5 node(s), actual=39.84s, pred=39.095703125s
shufflenet_v2_x1_0 20 node(s), actual=10.06s, pred=10.318361282348633s
mobilenet_v2 4 node(s), actual=60.15s, pred=60.044921875s
mobilenet_v2 8 node(s), actual=30.46s, pred=29.806642532348633s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=91.5703125s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=39.275390625s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=52.521484375s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=22.337892532348633s
resnext50_32x4d 3 node(s), actual=159.15s, pred=155.9375s
resnext50_32x4d 7 node(s), actual=68.27s, pred=67.24609375s
resnet18 18 node(s), actual=13.35s, pred=13.945314407348633s
resnet18 20 node(s), actual=12.56s, pred=12.644533157348633s
resnet18 20 node(s), actual=12.57s, pred=12.644533157348633s
vgg16 20 node(s), actual=34.17s, pred=35.984375s
densenet161 20 node(s), actual=31.07s, pred=30.425783157348633s
mobilenet_v2 20 node(s), actual=11.97s, pred=11.560548782348633s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=7.460938930511475s
wide_resnet50_2 20 node(s), actual=49.33s, pred=48.8671875s
efficientnet_b1 20 node(s), actual=32.07s, pred=32.203125s
efficientnet_b3 20 node(s), actual=44.87s, pred=43.615234375s
efficientnet_b6 20 node(s), actual=124.97s, pred=120.421875s
regnet_y_400mf 20 node(s), actual=8.16s, pred=7.628907680511475s
regnet_y_1_6gf 20 node(s), actual=14.48s, pred=14.523439407348633s
regnet_y_16gf 20 node(s), actual=56.21s, pred=56.47265625s
regnet_x_400mf 20 node(s), actual=7.71s, pred=7.343751430511475s
regnet_x_3_2gf 20 node(s), actual=15.42s, pred=14.191408157348633s
regnet_x_16gf 20 node(s), actual=42.25s, pred=41.310546875s
resnet18 18 node(s), actual=14.01s, pred=13.945314407348633s
squeezenet1_0 18 node(s), actual=4.06s, pred=3.9306657314300537s
googlenet 18 node(s), actual=9.46s, pred=9.257814407348633s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=15.164064407348633s
resnext50_32x4d 18 node(s), actual=27.21s, pred=26.445314407348633s
efficientnet_b0 18 node(s), actual=24.81s, pred=23.871095657348633s
efficientnet_b2 18 node(s), actual=38.01s, pred=37.71484375s
efficientnet_b4 18 node(s), actual=75.55s, pred=72.341796875s
efficientnet_b7 18 node(s), actual=201.01s, pred=192.9296875s
regnet_y_800mf 18 node(s), actual=9.66s, pred=10.011720657348633s
regnet_y_8gf 18 node(s), actual=34.78s, pred=34.328125s
regnet_y_32gf 18 node(s), actual=110.62s, pred=107.8671875s
regnet_x_1_6gf 18 node(s), actual=12.01s, pred=12.539064407348633s
regnet_x_8gf 18 node(s), actual=29.54s, pred=29.123048782348633s
regnet_x_32gf 18 node(s), actual=88.46s, pred=87.462890625s
vgg16 16 node(s), actual=43.1s, pred=43.98828125s
densenet161 16 node(s), actual=39.36s, pred=37.828125s
mobilenet_v2 16 node(s), actual=15.68s, pred=14.605470657348633s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=9.468751907348633s
wide_resnet50_2 16 node(s), actual=62.55s, pred=62.87109375s
efficientnet_b1 16 node(s), actual=40.15s, pred=42.173828125s
efficientnet_b3 16 node(s), actual=58.4s, pred=56.0078125s
efficientnet_b6 16 node(s), actual=154.52s, pred=155.890625s
regnet_y_400mf 16 node(s), actual=10.44s, pred=9.703126907348633s
regnet_y_1_6gf 16 node(s), actual=18.47s, pred=18.324220657348633s
regnet_y_16gf 16 node(s), actual=73.99s, pred=72.2734375s
regnet_x_400mf 16 node(s), actual=9.89s, pred=9.308595657348633s
regnet_x_3_2gf 16 node(s), actual=18.54s, pred=18.250001907348633s
regnet_x_16gf 16 node(s), actual=53.82s, pred=52.57421875s
resnet18 14 node(s), actual=17.78s, pred=17.667970657348633s
squeezenet1_0 14 node(s), actual=5.2s, pred=4.934571743011475s
googlenet 14 node(s), actual=11.79s, pred=11.765626907348633s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=19.554689407348633s
resnext50_32x4d 14 node(s), actual=34.45s, pred=33.87109375s
efficientnet_b0 14 node(s), actual=32.26s, pred=31.384767532348633s
efficientnet_b2 14 node(s), actual=50.23s, pred=49.240234375s
efficientnet_b4 14 node(s), actual=95.7s, pred=92.943359375s
efficientnet_b7 14 node(s), actual=250.51s, pred=251.193359375s
regnet_y_800mf 14 node(s), actual=12.36s, pred=12.625001907348633s
regnet_y_8gf 14 node(s), actual=44.72s, pred=44.921875s
regnet_y_32gf 14 node(s), actual=139.55s, pred=141.8828125s
regnet_x_1_6gf 14 node(s), actual=14.81s, pred=16.664064407348633s
regnet_x_8gf 14 node(s), actual=37.14s, pred=38.8671875s
regnet_x_32gf 14 node(s), actual=113.57s, pred=113.599609375s
vgg16 12 node(s), actual=56.64s, pred=57.29296875s
densenet161 12 node(s), actual=50.84s, pred=50.16796875s
mobilenet_v2 12 node(s), actual=20.51s, pred=19.675783157348633s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=12.814455032348633s
wide_resnet50_2 12 node(s), actual=82.99s, pred=86.203125s
efficientnet_b1 12 node(s), actual=56.88s, pred=58.771484375s
efficientnet_b3 12 node(s), actual=72.54s, pred=76.65625s
efficientnet_b6 12 node(s), actual=199.31s, pred=215.0s
regnet_y_400mf 12 node(s), actual=13.67s, pred=13.148439407348633s
regnet_y_1_6gf 12 node(s), actual=23.7s, pred=24.652345657348633s
resnet18 30 node(s), actual=8.38s, pred=8.734376907348633s
squeezenet1_0 30 node(s), actual=2.11s, pred=2.5400407314300537s
googlenet 30 node(s), actual=5.59s, pred=5.732423305511475s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=9.007814407348633s
resnext50_32x4d 30 node(s), actual=15.15s, pred=16.039064407348633s
efficientnet_b0 30 node(s), actual=13.69s, pred=13.361330032348633s
efficientnet_b2 30 node(s), actual=21.43s, pred=21.582033157348633s
efficientnet_b4 30 node(s), actual=39.86s, pred=43.49609375s
efficientnet_b7 30 node(s), actual=108.38s, pred=111.361328125s
regnet_y_800mf 30 node(s), actual=5.59s, pred=6.347657680511475s
regnet_y_8gf 30 node(s), actual=19.85s, pred=19.496095657348633s
regnet_y_32gf 30 node(s), actual=60.25s, pred=60.23828125s
regnet_x_1_6gf 30 node(s), actual=6.95s, pred=6.761720180511475s
regnet_x_8gf 30 node(s), actual=15.92s, pred=15.476564407348633s
regnet_x_32gf 30 node(s), actual=50.37s, pred=50.876953125s
vgg16 28 node(s), actual=22.52s, pred=26.851564407348633s
densenet161 28 node(s), actual=20.48s, pred=21.964845657348633s
mobilenet_v2 28 node(s), actual=7.64s, pred=8.081056594848633s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=5.162110805511475s
wide_resnet50_2 28 node(s), actual=32.54s, pred=32.8671875s
efficientnet_b1 28 node(s), actual=21.65s, pred=20.822267532348633s
efficientnet_b3 28 node(s), actual=29.43s, pred=29.455080032348633s
efficientnet_b6 28 node(s), actual=78.8s, pred=79.888671875s
regnet_y_400mf 28 node(s), actual=5.21s, pred=5.265626430511475s
regnet_y_1_6gf 28 node(s), actual=9.58s, pred=10.187501907348633s
regnet_y_16gf 28 node(s), actual=38.5s, pred=38.41015625s
regnet_x_400mf 28 node(s), actual=4.91s, pred=5.095704555511475s
regnet_x_3_2gf 28 node(s), actual=9.92s, pred=9.546876907348633s
regnet_x_16gf 28 node(s), actual=27.79s, pred=28.431642532348633s
resnet18 26 node(s), actual=9.27s, pred=9.937501907348633s
squeezenet1_0 26 node(s), actual=2.4s, pred=2.8603532314300537s
googlenet 26 node(s), actual=6.23s, pred=6.546876430511475s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=10.427736282348633s
resnext50_32x4d 26 node(s), actual=17.56s, pred=18.445314407348633s
efficientnet_b0 26 node(s), actual=15.3s, pred=15.783205032348633s
efficientnet_b2 26 node(s), actual=24.2s, pred=25.306642532348633s
efficientnet_b4 26 node(s), actual=46.7s, pred=50.150390625s
efficientnet_b7 26 node(s), actual=125.82s, pred=130.18359375s
regnet_y_800mf 26 node(s), actual=6.1s, pred=7.191407680511475s
regnet_y_8gf 26 node(s), actual=22.94s, pred=22.917970657348633s
regnet_y_32gf 26 node(s), actual=72.23s, pred=71.23046875s
regnet_x_1_6gf 26 node(s), actual=7.98s, pred=8.095705032348633s
regnet_x_8gf 26 node(s), actual=18.4s, pred=18.626955032348633s
regnet_x_32gf 26 node(s), actual=57.85s, pred=59.318359375s

# ppuda + n_layers - same
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 16.682 (167 test samples)
resnet18 6 node(s), actual=40.36s, pred=42.63117980957031s
resnet18 14 node(s), actual=17.42s, pred=18.970474243164062s
squeezenet1_0 1 node(s), actual=60.3s, pred=88.01849365234375s
squeezenet1_0 8 node(s), actual=8.82s, pred=16.423065185546875s
squeezenet1_0 16 node(s), actual=4.75s, pred=11.430000305175781s
alexnet 2 node(s), actual=94.59s, pred=210.4315643310547s
alexnet 10 node(s), actual=21.86s, pred=-14.404659271240234s
alexnet 18 node(s), actual=13.38s, pred=-39.345726013183594s
vgg16 4 node(s), actual=166.72s, pred=144.5991668701172s
vgg16 12 node(s), actual=59.3s, pred=39.47760772705078s
vgg16 20 node(s), actual=37.52s, pred=18.467041015625s
densenet161 4 node(s), actual=151.04s, pred=147.46923828125s
densenet161 8 node(s), actual=77.25s, pred=74.778076171875s
googlenet 3 node(s), actual=52.03s, pred=51.679840087890625s
googlenet 7 node(s), actual=23.56s, pred=23.360382080078125s
shufflenet_v2_x1_0 2 node(s), actual=97.55s, pred=120.569091796875s
shufflenet_v2_x1_0 6 node(s), actual=32.56s, pred=39.482177734375s
mobilenet_v2 1 node(s), actual=240.76s, pred=303.70440673828125s
mobilenet_v2 5 node(s), actual=48.13s, pred=67.5518798828125s
mobilenet_v2 20 node(s), actual=12.11s, pred=23.56744384765625s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=55.49493408203125s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=26.38818359375s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=43.812255859375s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=17.23663330078125s
resnext50_32x4d 4 node(s), actual=118.47s, pred=118.3800048828125s
resnext50_32x4d 8 node(s), actual=60.59s, pred=58.56103515625s
resnet18 4 node(s), actual=58.88s, pred=63.365020751953125s
resnet18 12 node(s), actual=20.55s, pred=21.92601776123047s
resnet18 20 node(s), actual=13.22s, pred=13.651962280273438s
squeezenet1_0 6 node(s), actual=11.77s, pred=19.760757446289062s
squeezenet1_0 14 node(s), actual=5.39s, pred=12.142333984375s
alexnet 1 node(s), actual=182.95s, pred=492.40521240234375s
alexnet 8 node(s), actual=26.3s, pred=-0.37174224853515625s
alexnet 16 node(s), actual=14.42s, pred=-35.4492301940918s
vgg16 2 node(s), actual=318.45s, pred=302.496337890625s
vgg16 10 node(s), actual=69.62s, pred=49.984619140625s
vgg16 18 node(s), actual=41.38s, pred=21.968505859375s
densenet161 3 node(s), actual=197.37s, pred=195.9658203125s
densenet161 7 node(s), actual=87.5s, pred=85.15771484375s
googlenet 2 node(s), actual=77.18s, pred=76.5821533203125s
googlenet 6 node(s), actual=26.82s, pred=26.892242431640625s
shufflenet_v2_x1_0 1 node(s), actual=191.7s, pred=243.058837890625s
shufflenet_v2_x1_0 5 node(s), actual=39.84s, pred=47.57049560546875s
shufflenet_v2_x1_0 20 node(s), actual=10.06s, pred=11.21044921875s
mobilenet_v2 4 node(s), actual=60.15s, pred=82.23419189453125s
mobilenet_v2 8 node(s), actual=30.46s, pred=45.54791259765625s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=74.9354248046875s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=30.5423583984375s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=61.565399169921875s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=21.029205322265625s
resnext50_32x4d 3 node(s), actual=159.15s, pred=158.29541015625s
resnext50_32x4d 7 node(s), actual=68.27s, pred=67.1026611328125s
resnet18 18 node(s), actual=13.35s, pred=15.030647277832031s
resnet18 20 node(s), actual=12.56s, pred=13.651962280273438s
resnet18 20 node(s), actual=12.57s, pred=13.651962280273438s
vgg16 20 node(s), actual=34.17s, pred=18.467041015625s
densenet161 20 node(s), actual=31.07s, pred=31.1943359375s
mobilenet_v2 20 node(s), actual=11.97s, pred=23.56744384765625s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=1.32196044921875s
wide_resnet50_2 20 node(s), actual=49.33s, pred=28.135009765625s
efficientnet_b1 20 node(s), actual=32.07s, pred=26.716064453125s
efficientnet_b3 20 node(s), actual=44.87s, pred=55.681640625s
efficientnet_b6 20 node(s), actual=124.97s, pred=128.19140625s
regnet_y_400mf 20 node(s), actual=8.16s, pred=37.689697265625s
regnet_y_1_6gf 20 node(s), actual=14.48s, pred=18.078369140625s
regnet_y_16gf 20 node(s), actual=56.21s, pred=90.914306640625s
regnet_x_400mf 20 node(s), actual=7.71s, pred=-0.042724609375s
regnet_x_3_2gf 20 node(s), actual=15.42s, pred=39.728759765625s
regnet_x_16gf 20 node(s), actual=42.25s, pred=28.75146484375s
resnet18 18 node(s), actual=14.01s, pred=15.030647277832031s
squeezenet1_0 18 node(s), actual=4.06s, pred=10.876235961914062s
googlenet 18 node(s), actual=9.46s, pred=10.4307861328125s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=10.24566650390625s
resnext50_32x4d 18 node(s), actual=27.21s, pred=25.3563232421875s
efficientnet_b0 18 node(s), actual=24.81s, pred=16.8538818359375s
efficientnet_b2 18 node(s), actual=38.01s, pred=34.2027587890625s
efficientnet_b4 18 node(s), actual=75.55s, pred=57.30224609375s
efficientnet_b7 18 node(s), actual=201.01s, pred=193.71875s
regnet_y_800mf 18 node(s), actual=9.66s, pred=-61.22283935546875s
regnet_y_8gf 18 node(s), actual=34.78s, pred=47.3944091796875s
regnet_y_32gf 18 node(s), actual=110.62s, pred=114.9677734375s
regnet_x_1_6gf 18 node(s), actual=12.01s, pred=8.040283203125s
regnet_x_8gf 18 node(s), actual=29.54s, pred=19.427490234375s
regnet_x_32gf 18 node(s), actual=88.46s, pred=53.816162109375s
vgg16 16 node(s), actual=43.1s, pred=26.345474243164062s
densenet161 16 node(s), actual=39.36s, pred=38.45654296875s
mobilenet_v2 16 node(s), actual=15.68s, pred=27.22918701171875s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=3.9727783203125s
wide_resnet50_2 16 node(s), actual=62.55s, pred=33.811279296875s
efficientnet_b1 16 node(s), actual=40.15s, pred=32.6434326171875s
efficientnet_b3 16 node(s), actual=58.4s, pred=62.62548828125s
efficientnet_b6 16 node(s), actual=154.52s, pred=139.09033203125s
regnet_y_400mf 16 node(s), actual=10.44s, pred=43.4720458984375s
regnet_y_1_6gf 16 node(s), actual=18.47s, pred=26.7747802734375s
regnet_y_16gf 16 node(s), actual=73.99s, pred=98.3720703125s
regnet_x_400mf 16 node(s), actual=9.89s, pred=5.1436767578125s
regnet_x_3_2gf 16 node(s), actual=18.54s, pred=45.7034912109375s
regnet_x_16gf 16 node(s), actual=53.82s, pred=35.3409423828125s
resnet18 14 node(s), actual=17.78s, pred=18.970474243164062s
squeezenet1_0 14 node(s), actual=5.2s, pred=12.142333984375s
googlenet 14 node(s), actual=11.79s, pred=12.77935791015625s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=13.93359375s
resnext50_32x4d 14 node(s), actual=34.45s, pred=32.944091796875s
efficientnet_b0 14 node(s), actual=32.26s, pred=22.32806396484375s
efficientnet_b2 14 node(s), actual=50.23s, pred=41.75537109375s
efficientnet_b4 14 node(s), actual=95.7s, pred=67.33642578125s
efficientnet_b7 14 node(s), actual=250.51s, pred=210.5927734375s
regnet_y_800mf 14 node(s), actual=12.36s, pred=-53.63580322265625s
regnet_y_8gf 14 node(s), actual=44.72s, pred=56.828857421875s
regnet_y_32gf 14 node(s), actual=139.55s, pred=124.8095703125s
regnet_x_1_6gf 14 node(s), actual=14.81s, pred=14.72412109375s
regnet_x_8gf 14 node(s), actual=37.14s, pred=27.041015625s
regnet_x_32gf 14 node(s), actual=113.57s, pred=62.09423828125s
vgg16 12 node(s), actual=56.64s, pred=39.47760772705078s
densenet161 12 node(s), actual=50.84s, pred=50.5615234375s
mobilenet_v2 12 node(s), actual=20.51s, pred=33.3336181640625s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=8.3922119140625s
wide_resnet50_2 12 node(s), actual=82.99s, pred=43.27337646484375s
efficientnet_b1 12 node(s), actual=56.88s, pred=42.52392578125s
efficientnet_b3 12 node(s), actual=72.54s, pred=74.1993408203125s
efficientnet_b6 12 node(s), actual=199.31s, pred=157.25634765625s
regnet_y_400mf 12 node(s), actual=13.67s, pred=53.1104736328125s
regnet_y_1_6gf 12 node(s), actual=23.7s, pred=41.27099609375s
resnet18 30 node(s), actual=8.38s, pred=9.516654968261719s
squeezenet1_0 30 node(s), actual=2.11s, pred=9.10540771484375s
googlenet 30 node(s), actual=5.59s, pred=7.14447021484375s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=5.08428955078125s
resnext50_32x4d 30 node(s), actual=15.15s, pred=14.73486328125s
efficientnet_b0 30 node(s), actual=13.69s, pred=9.191650390625s
efficientnet_b2 30 node(s), actual=21.43s, pred=23.63134765625s
efficientnet_b4 30 node(s), actual=39.86s, pred=43.256103515625s
efficientnet_b7 30 node(s), actual=108.38s, pred=170.097412109375s
regnet_y_800mf 30 node(s), actual=5.59s, pred=-71.84307861328125s
regnet_y_8gf 30 node(s), actual=19.85s, pred=34.187744140625s
regnet_y_32gf 30 node(s), actual=60.25s, pred=101.191162109375s
regnet_x_1_6gf 30 node(s), actual=6.95s, pred=-1.3148193359375s
regnet_x_8gf 30 node(s), actual=15.92s, pred=8.770751953125s
regnet_x_32gf 30 node(s), actual=50.37s, pred=42.2281494140625s
vgg16 28 node(s), actual=22.52s, pred=9.46392822265625s
densenet161 28 node(s), actual=20.48s, pred=22.894775390625s
mobilenet_v2 28 node(s), actual=7.64s, pred=19.383056640625s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=-1.70672607421875s
wide_resnet50_2 28 node(s), actual=32.54s, pred=21.64849853515625s
efficientnet_b1 28 node(s), actual=21.65s, pred=19.9427490234375s
efficientnet_b3 28 node(s), actual=29.43s, pred=47.7471923828125s
efficientnet_b6 28 node(s), actual=78.8s, pred=115.736083984375s
regnet_y_400mf 28 node(s), actual=5.21s, pred=31.08245849609375s
regnet_y_1_6gf 28 node(s), actual=9.58s, pred=8.1405029296875s
regnet_y_16gf 28 node(s), actual=38.5s, pred=82.3919677734375s
regnet_x_400mf 28 node(s), actual=4.91s, pred=-5.969482421875s
regnet_x_3_2gf 28 node(s), actual=9.92s, pred=32.9019775390625s
regnet_x_16gf 28 node(s), actual=27.79s, pred=21.2218017578125s
resnet18 26 node(s), actual=9.27s, pred=10.788970947265625s
squeezenet1_0 26 node(s), actual=2.4s, pred=9.513900756835938s
googlenet 26 node(s), actual=6.23s, pred=7.90277099609375s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=6.27508544921875s
resnext50_32x4d 26 node(s), actual=17.56s, pred=17.185791015625s
efficientnet_b0 26 node(s), actual=15.3s, pred=10.9595947265625s
efficientnet_b2 26 node(s), actual=24.2s, pred=26.07080078125s
efficientnet_b4 26 node(s), actual=46.7s, pred=46.498046875s
efficientnet_b7 26 node(s), actual=125.82s, pred=175.548828125s
regnet_y_800mf 26 node(s), actual=6.1s, pred=-69.392333984375s
regnet_y_8gf 26 node(s), actual=22.94s, pred=37.235107421875s
regnet_y_32gf 26 node(s), actual=72.23s, pred=104.3701171875s
regnet_x_1_6gf 26 node(s), actual=7.98s, pred=0.843994140625s
regnet_x_8gf 26 node(s), actual=18.4s, pred=11.229736328125s
regnet_x_32gf 26 node(s), actual=57.85s, pred=44.9019775390625s

# ppuda + n_params - same
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 41.055 (167 test samples)
resnet18 6 node(s), actual=40.36s, pred=0.9339511394500732s
resnet18 14 node(s), actual=17.42s, pred=0.9339511394500732s
squeezenet1_0 1 node(s), actual=60.3s, pred=0.004096627235412598s
squeezenet1_0 8 node(s), actual=8.82s, pred=0.004096627235412598s
squeezenet1_0 16 node(s), actual=4.75s, pred=0.004096627235412598s
alexnet 2 node(s), actual=94.59s, pred=24.307777404785156s
alexnet 10 node(s), actual=21.86s, pred=24.307777404785156s
alexnet 18 node(s), actual=13.38s, pred=24.307777404785156s
vgg16 4 node(s), actual=166.72s, pred=134.73326110839844s
vgg16 12 node(s), actual=59.3s, pred=134.73326110839844s
vgg16 20 node(s), actual=37.52s, pred=134.73326110839844s
densenet161 4 node(s), actual=151.04s, pred=5.243375778198242s
densenet161 8 node(s), actual=77.25s, pred=5.243375778198242s
googlenet 3 node(s), actual=52.03s, pred=0.23510538041591644s
googlenet 7 node(s), actual=23.56s, pred=0.23510538041591644s
shufflenet_v2_x1_0 2 node(s), actual=97.55s, pred=0.011931822635233402s
shufflenet_v2_x1_0 6 node(s), actual=32.56s, pred=0.011931822635233402s
mobilenet_v2 1 node(s), actual=240.76s, pred=0.03736985847353935s
mobilenet_v2 5 node(s), actual=48.13s, pred=0.03736985847353935s
mobilenet_v2 20 node(s), actual=12.11s, pred=0.03736985847353935s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=0.13270142674446106s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=0.13270142674446106s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=0.01744295097887516s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=0.01744295097887516s
resnext50_32x4d 4 node(s), actual=118.47s, pred=3.9516963958740234s
resnext50_32x4d 8 node(s), actual=60.59s, pred=3.9516963958740234s
resnet18 4 node(s), actual=58.88s, pred=0.9339511394500732s
resnet18 12 node(s), actual=20.55s, pred=0.9339511394500732s
resnet18 20 node(s), actual=13.22s, pred=0.9339511394500732s
squeezenet1_0 6 node(s), actual=11.77s, pred=0.004096627235412598s
squeezenet1_0 14 node(s), actual=5.39s, pred=0.004096627235412598s
alexnet 1 node(s), actual=182.95s, pred=24.307777404785156s
alexnet 8 node(s), actual=26.3s, pred=24.307777404785156s
alexnet 16 node(s), actual=14.42s, pred=24.307777404785156s
vgg16 2 node(s), actual=318.45s, pred=134.73326110839844s
vgg16 10 node(s), actual=69.62s, pred=134.73326110839844s
vgg16 18 node(s), actual=41.38s, pred=134.73326110839844s
densenet161 3 node(s), actual=197.37s, pred=5.243375778198242s
densenet161 7 node(s), actual=87.5s, pred=5.243375778198242s
googlenet 2 node(s), actual=77.18s, pred=0.23510538041591644s
googlenet 6 node(s), actual=26.82s, pred=0.23510538041591644s
shufflenet_v2_x1_0 1 node(s), actual=191.7s, pred=0.011931822635233402s
shufflenet_v2_x1_0 5 node(s), actual=39.84s, pred=0.011931822635233402s
shufflenet_v2_x1_0 20 node(s), actual=10.06s, pred=0.011931822635233402s
mobilenet_v2 4 node(s), actual=60.15s, pred=0.03736985847353935s
mobilenet_v2 8 node(s), actual=30.46s, pred=0.03736985847353935s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=0.13270142674446106s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=0.13270142674446106s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=0.01744295097887516s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=0.01744295097887516s
resnext50_32x4d 3 node(s), actual=159.15s, pred=3.9516963958740234s
resnext50_32x4d 7 node(s), actual=68.27s, pred=3.9516963958740234s
resnet18 18 node(s), actual=13.35s, pred=0.9339511394500732s
resnet18 20 node(s), actual=12.56s, pred=0.9339511394500732s
resnet18 20 node(s), actual=12.57s, pred=0.9339511394500732s
vgg16 20 node(s), actual=34.17s, pred=134.73326110839844s
densenet161 20 node(s), actual=31.07s, pred=5.243375778198242s
mobilenet_v2 20 node(s), actual=11.97s, pred=0.03736985847353935s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=0.01744295097887516s
wide_resnet50_2 20 node(s), actual=49.33s, pred=33.38698959350586s
efficientnet_b1 20 node(s), actual=32.07s, pred=0.3181312680244446s
efficientnet_b3 20 node(s), actual=44.87s, pred=0.8570809364318848s
efficientnet_b6 20 node(s), actual=124.97s, pred=12.409513473510742s
regnet_y_400mf 20 node(s), actual=8.16s, pred=0.1140572652220726s
regnet_y_1_6gf 20 node(s), actual=14.48s, pred=0.795916736125946s
regnet_y_16gf 20 node(s), actual=56.21s, pred=48.52141189575195s
regnet_x_400mf 20 node(s), actual=7.71s, pred=0.19421404600143433s
regnet_x_3_2gf 20 node(s), actual=15.42s, pred=1.5270097255706787s
regnet_x_16gf 20 node(s), actual=42.25s, pred=20.39322853088379s
resnet18 18 node(s), actual=14.01s, pred=0.9339511394500732s
squeezenet1_0 18 node(s), actual=4.06s, pred=0.004096627235412598s
googlenet 18 node(s), actual=9.46s, pred=0.23510538041591644s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=0.13270142674446106s
resnext50_32x4d 18 node(s), actual=27.21s, pred=3.9516963958740234s
efficientnet_b0 18 node(s), actual=24.81s, pred=0.12073758244514465s
efficientnet_b2 18 node(s), actual=38.01s, pred=0.4446254372596741s
efficientnet_b4 18 node(s), actual=75.55s, pred=2.3050787448883057s
efficientnet_b7 18 node(s), actual=201.01s, pred=30.417634963989258s
regnet_y_800mf 18 node(s), actual=9.66s, pred=0.23890972137451172s
regnet_y_8gf 18 node(s), actual=34.78s, pred=10.439973831176758s
regnet_y_32gf 18 node(s), actual=110.62s, pred=149.29078674316406s
regnet_x_1_6gf 18 node(s), actual=12.01s, pred=0.5128976702690125s
regnet_x_8gf 18 node(s), actual=29.54s, pred=10.600441932678223s
regnet_x_32gf 18 node(s), actual=88.46s, pred=82.85138702392578s
vgg16 16 node(s), actual=43.1s, pred=134.73326110839844s
densenet161 16 node(s), actual=39.36s, pred=5.243375778198242s
mobilenet_v2 16 node(s), actual=15.68s, pred=0.03736985847353935s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=0.01744295097887516s
wide_resnet50_2 16 node(s), actual=62.55s, pred=33.38698959350586s
efficientnet_b1 16 node(s), actual=40.15s, pred=0.3181312680244446s
efficientnet_b3 16 node(s), actual=58.4s, pred=0.8570809364318848s
efficientnet_b6 16 node(s), actual=154.52s, pred=12.409513473510742s
regnet_y_400mf 16 node(s), actual=10.44s, pred=0.1140572652220726s
regnet_y_1_6gf 16 node(s), actual=18.47s, pred=0.795916736125946s
regnet_y_16gf 16 node(s), actual=73.99s, pred=48.52141189575195s
regnet_x_400mf 16 node(s), actual=9.89s, pred=0.19421404600143433s
regnet_x_3_2gf 16 node(s), actual=18.54s, pred=1.5270097255706787s
regnet_x_16gf 16 node(s), actual=53.82s, pred=20.39322853088379s
resnet18 14 node(s), actual=17.78s, pred=0.9339511394500732s
squeezenet1_0 14 node(s), actual=5.2s, pred=0.004096627235412598s
googlenet 14 node(s), actual=11.79s, pred=0.23510538041591644s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=0.13270142674446106s
resnext50_32x4d 14 node(s), actual=34.45s, pred=3.9516963958740234s
efficientnet_b0 14 node(s), actual=32.26s, pred=0.12073758244514465s
efficientnet_b2 14 node(s), actual=50.23s, pred=0.4446254372596741s
efficientnet_b4 14 node(s), actual=95.7s, pred=2.3050787448883057s
efficientnet_b7 14 node(s), actual=250.51s, pred=30.417634963989258s
regnet_y_800mf 14 node(s), actual=12.36s, pred=0.23890972137451172s
regnet_y_8gf 14 node(s), actual=44.72s, pred=10.439973831176758s
regnet_y_32gf 14 node(s), actual=139.55s, pred=149.29078674316406s
regnet_x_1_6gf 14 node(s), actual=14.81s, pred=0.5128976702690125s
regnet_x_8gf 14 node(s), actual=37.14s, pred=10.600441932678223s
regnet_x_32gf 14 node(s), actual=113.57s, pred=82.85138702392578s
vgg16 12 node(s), actual=56.64s, pred=134.73326110839844s
densenet161 12 node(s), actual=50.84s, pred=5.243375778198242s
mobilenet_v2 12 node(s), actual=20.51s, pred=0.03736985847353935s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=0.01744295097887516s
wide_resnet50_2 12 node(s), actual=82.99s, pred=33.38698959350586s
efficientnet_b1 12 node(s), actual=56.88s, pred=0.3181312680244446s
efficientnet_b3 12 node(s), actual=72.54s, pred=0.8570809364318848s
efficientnet_b6 12 node(s), actual=199.31s, pred=12.409513473510742s
regnet_y_400mf 12 node(s), actual=13.67s, pred=0.1140572652220726s
regnet_y_1_6gf 12 node(s), actual=23.7s, pred=0.795916736125946s
resnet18 30 node(s), actual=8.38s, pred=0.9339511394500732s
squeezenet1_0 30 node(s), actual=2.11s, pred=0.004096627235412598s
googlenet 30 node(s), actual=5.59s, pred=0.23510538041591644s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=0.13270142674446106s
resnext50_32x4d 30 node(s), actual=15.15s, pred=3.9516963958740234s
efficientnet_b0 30 node(s), actual=13.69s, pred=0.12073758244514465s
efficientnet_b2 30 node(s), actual=21.43s, pred=0.4446254372596741s
efficientnet_b4 30 node(s), actual=39.86s, pred=2.3050787448883057s
efficientnet_b7 30 node(s), actual=108.38s, pred=30.417634963989258s
regnet_y_800mf 30 node(s), actual=5.59s, pred=0.23890972137451172s
regnet_y_8gf 30 node(s), actual=19.85s, pred=10.439973831176758s
regnet_y_32gf 30 node(s), actual=60.25s, pred=149.29078674316406s
regnet_x_1_6gf 30 node(s), actual=6.95s, pred=0.5128976702690125s
regnet_x_8gf 30 node(s), actual=15.92s, pred=10.600441932678223s
regnet_x_32gf 30 node(s), actual=50.37s, pred=82.85138702392578s
vgg16 28 node(s), actual=22.52s, pred=134.73326110839844s
densenet161 28 node(s), actual=20.48s, pred=5.243375778198242s
mobilenet_v2 28 node(s), actual=7.64s, pred=0.03736985847353935s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=0.01744295097887516s
wide_resnet50_2 28 node(s), actual=32.54s, pred=33.38698959350586s
efficientnet_b1 28 node(s), actual=21.65s, pred=0.3181312680244446s
efficientnet_b3 28 node(s), actual=29.43s, pred=0.8570809364318848s
efficientnet_b6 28 node(s), actual=78.8s, pred=12.409513473510742s
regnet_y_400mf 28 node(s), actual=5.21s, pred=0.1140572652220726s
regnet_y_1_6gf 28 node(s), actual=9.58s, pred=0.795916736125946s
regnet_y_16gf 28 node(s), actual=38.5s, pred=48.52141189575195s
regnet_x_400mf 28 node(s), actual=4.91s, pred=0.19421404600143433s
regnet_x_3_2gf 28 node(s), actual=9.92s, pred=1.5270097255706787s
regnet_x_16gf 28 node(s), actual=27.79s, pred=20.39322853088379s
resnet18 26 node(s), actual=9.27s, pred=0.9339511394500732s
squeezenet1_0 26 node(s), actual=2.4s, pred=0.004096627235412598s
googlenet 26 node(s), actual=6.23s, pred=0.23510538041591644s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=0.13270142674446106s
resnext50_32x4d 26 node(s), actual=17.56s, pred=3.9516963958740234s
efficientnet_b0 26 node(s), actual=15.3s, pred=0.12073758244514465s
efficientnet_b2 26 node(s), actual=24.2s, pred=0.4446254372596741s
efficientnet_b4 26 node(s), actual=46.7s, pred=2.3050787448883057s
efficientnet_b7 26 node(s), actual=125.82s, pred=30.417634963989258s
regnet_y_800mf 26 node(s), actual=6.1s, pred=0.23890972137451172s
regnet_y_8gf 26 node(s), actual=22.94s, pred=10.439973831176758s
regnet_y_32gf 26 node(s), actual=72.23s, pred=149.29078674316406s
regnet_x_1_6gf 26 node(s), actual=7.98s, pred=0.5128976702690125s
regnet_x_8gf 26 node(s), actual=18.4s, pred=10.600441932678223s
regnet_x_32gf 26 node(s), actual=57.85s, pred=82.85138702392578s

# ppuda + n_layers + n_params - same
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 32.031 (167 test samples)
resnet18 6 node(s), actual=40.36s, pred=2.54457688331604s
resnet18 14 node(s), actual=17.42s, pred=2.544577121734619s
squeezenet1_0 1 node(s), actual=60.3s, pred=0.16104109585285187s
squeezenet1_0 8 node(s), actual=8.82s, pred=0.1610412895679474s
squeezenet1_0 16 node(s), actual=4.75s, pred=0.16104130446910858s
alexnet 2 node(s), actual=94.59s, pred=13.558517456054688s
alexnet 10 node(s), actual=21.86s, pred=13.558525085449219s
alexnet 18 node(s), actual=13.38s, pred=13.558526039123535s
vgg16 4 node(s), actual=166.72s, pred=69.85382080078125s
vgg16 12 node(s), actual=59.3s, pred=69.85382843017578s
vgg16 20 node(s), actual=37.52s, pred=69.85382843017578s
densenet161 4 node(s), actual=151.04s, pred=50.60960388183594s
densenet161 8 node(s), actual=77.25s, pred=50.60960388183594s
googlenet 3 node(s), actual=52.03s, pred=2.8437018394470215s
googlenet 7 node(s), actual=23.56s, pred=2.8437023162841797s
shufflenet_v2_x1_0 2 node(s), actual=97.55s, pred=0.7256901264190674s
shufflenet_v2_x1_0 6 node(s), actual=32.56s, pred=0.7256902456283569s
mobilenet_v2 1 node(s), actual=240.76s, pred=1.2057937383651733s
mobilenet_v2 5 node(s), actual=48.13s, pred=1.205794334411621s
mobilenet_v2 20 node(s), actual=12.11s, pred=1.205794334411621s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=2.7254021167755127s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=2.7254021167755127s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=0.8207815289497375s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=0.8207815885543823s
resnext50_32x4d 4 node(s), actual=118.47s, pred=12.42113208770752s
resnext50_32x4d 8 node(s), actual=60.59s, pred=12.421133041381836s
resnet18 4 node(s), actual=58.88s, pred=2.544576406478882s
resnet18 12 node(s), actual=20.55s, pred=2.544577121734619s
resnet18 20 node(s), actual=13.22s, pred=2.544577121734619s
squeezenet1_0 6 node(s), actual=11.77s, pred=0.1610412895679474s
squeezenet1_0 14 node(s), actual=5.39s, pred=0.16104130446910858s
alexnet 1 node(s), actual=182.95s, pred=13.55850887298584s
alexnet 8 node(s), actual=26.3s, pred=13.558525085449219s
alexnet 16 node(s), actual=14.42s, pred=13.558526039123535s
vgg16 2 node(s), actual=318.45s, pred=69.85381317138672s
vgg16 10 node(s), actual=69.62s, pred=69.85382843017578s
vgg16 18 node(s), actual=41.38s, pred=69.85382843017578s
densenet161 3 node(s), actual=197.37s, pred=50.60960006713867s
densenet161 7 node(s), actual=87.5s, pred=50.60960388183594s
googlenet 2 node(s), actual=77.18s, pred=2.8437016010284424s
googlenet 6 node(s), actual=26.82s, pred=2.8437023162841797s
shufflenet_v2_x1_0 1 node(s), actual=191.7s, pred=0.7256899476051331s
shufflenet_v2_x1_0 5 node(s), actual=39.84s, pred=0.7256902456283569s
shufflenet_v2_x1_0 20 node(s), actual=10.06s, pred=0.7256903052330017s
mobilenet_v2 4 node(s), actual=60.15s, pred=1.2057942152023315s
mobilenet_v2 8 node(s), actual=30.46s, pred=1.205794334411621s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=2.7254018783569336s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=2.7254021167755127s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=0.8207814693450928s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=0.8207815885543823s
resnext50_32x4d 3 node(s), actual=159.15s, pred=12.421131134033203s
resnext50_32x4d 7 node(s), actual=68.27s, pred=12.421133041381836s
resnet18 18 node(s), actual=13.35s, pred=2.544577121734619s
resnet18 20 node(s), actual=12.56s, pred=2.544577121734619s
resnet18 20 node(s), actual=12.57s, pred=2.544577121734619s
vgg16 20 node(s), actual=34.17s, pred=69.85382843017578s
densenet161 20 node(s), actual=31.07s, pred=50.60960388183594s
mobilenet_v2 20 node(s), actual=11.97s, pred=1.205794334411621s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=0.8207816481590271s
wide_resnet50_2 20 node(s), actual=49.33s, pred=44.24153518676758s
efficientnet_b1 20 node(s), actual=32.07s, pred=8.133718490600586s
efficientnet_b3 20 node(s), actual=44.87s, pred=15.175103187561035s
efficientnet_b6 20 node(s), actual=124.97s, pred=101.65255737304688s
regnet_y_400mf 20 node(s), actual=8.16s, pred=3.542290687561035s
regnet_y_1_6gf 20 node(s), actual=14.48s, pred=15.548686027526855s
regnet_y_16gf 20 node(s), actual=56.21s, pred=98.74420166015625s
regnet_x_400mf 20 node(s), actual=7.71s, pred=4.13825798034668s
regnet_x_3_2gf 20 node(s), actual=15.42s, pred=13.4276704788208s
regnet_x_16gf 20 node(s), actual=42.25s, pred=49.24298095703125s
resnet18 18 node(s), actual=14.01s, pred=2.544577121734619s
squeezenet1_0 18 node(s), actual=4.06s, pred=0.16104131937026978s
googlenet 18 node(s), actual=9.46s, pred=2.843702554702759s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=2.725402355194092s
resnext50_32x4d 18 node(s), actual=27.21s, pred=12.421133995056152s
efficientnet_b0 18 node(s), actual=24.81s, pred=3.5394604206085205s
efficientnet_b2 18 node(s), actual=38.01s, pred=9.64121150970459s
efficientnet_b4 18 node(s), actual=75.55s, pred=30.79716682434082s
efficientnet_b7 18 node(s), actual=201.01s, pred=196.2703857421875s
regnet_y_800mf 18 node(s), actual=9.66s, pred=4.555730819702148s
regnet_y_8gf 18 node(s), actual=34.78s, pred=39.341583251953125s
regnet_y_32gf 18 node(s), actual=110.62s, pred=212.01112365722656s
regnet_x_1_6gf 18 node(s), actual=12.01s, pred=5.670960903167725s
regnet_x_8gf 18 node(s), actual=29.54s, pred=35.25986099243164s
regnet_x_32gf 18 node(s), actual=88.46s, pred=118.34789276123047s
vgg16 16 node(s), actual=43.1s, pred=69.85382843017578s
densenet161 16 node(s), actual=39.36s, pred=50.60960388183594s
mobilenet_v2 16 node(s), actual=15.68s, pred=1.205794334411621s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=0.8207816481590271s
wide_resnet50_2 16 node(s), actual=62.55s, pred=44.24153518676758s
efficientnet_b1 16 node(s), actual=40.15s, pred=8.133718490600586s
efficientnet_b3 16 node(s), actual=58.4s, pred=15.175103187561035s
efficientnet_b6 16 node(s), actual=154.52s, pred=101.65255737304688s
regnet_y_400mf 16 node(s), actual=10.44s, pred=3.542290687561035s
regnet_y_1_6gf 16 node(s), actual=18.47s, pred=15.548686027526855s
regnet_y_16gf 16 node(s), actual=73.99s, pred=98.74420166015625s
regnet_x_400mf 16 node(s), actual=9.89s, pred=4.1382575035095215s
regnet_x_3_2gf 16 node(s), actual=18.54s, pred=13.4276704788208s
regnet_x_16gf 16 node(s), actual=53.82s, pred=49.24298095703125s
resnet18 14 node(s), actual=17.78s, pred=2.544577121734619s
squeezenet1_0 14 node(s), actual=5.2s, pred=0.16104130446910858s
googlenet 14 node(s), actual=11.79s, pred=2.8437023162841797s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=2.725402355194092s
resnext50_32x4d 14 node(s), actual=34.45s, pred=12.421133041381836s
efficientnet_b0 14 node(s), actual=32.26s, pred=3.5394601821899414s
efficientnet_b2 14 node(s), actual=50.23s, pred=9.64121150970459s
efficientnet_b4 14 node(s), actual=95.7s, pred=30.79716682434082s
efficientnet_b7 14 node(s), actual=250.51s, pred=196.2703857421875s
regnet_y_800mf 14 node(s), actual=12.36s, pred=4.555730819702148s
regnet_y_8gf 14 node(s), actual=44.72s, pred=39.341583251953125s
regnet_y_32gf 14 node(s), actual=139.55s, pred=212.01112365722656s
regnet_x_1_6gf 14 node(s), actual=14.81s, pred=5.670960903167725s
regnet_x_8gf 14 node(s), actual=37.14s, pred=35.25986099243164s
regnet_x_32gf 14 node(s), actual=113.57s, pred=118.34788513183594s
vgg16 12 node(s), actual=56.64s, pred=69.85382843017578s
densenet161 12 node(s), actual=50.84s, pred=50.60960388183594s
mobilenet_v2 12 node(s), actual=20.51s, pred=1.205794334411621s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=0.8207815885543823s
wide_resnet50_2 12 node(s), actual=82.99s, pred=44.24153518676758s
efficientnet_b1 12 node(s), actual=56.88s, pred=8.133718490600586s
efficientnet_b3 12 node(s), actual=72.54s, pred=15.175103187561035s
efficientnet_b6 12 node(s), actual=199.31s, pred=101.65255737304688s
regnet_y_400mf 12 node(s), actual=13.67s, pred=3.542290687561035s
regnet_y_1_6gf 12 node(s), actual=23.7s, pred=15.548686027526855s
resnet18 30 node(s), actual=8.38s, pred=2.5445773601531982s
squeezenet1_0 30 node(s), actual=2.11s, pred=0.16104131937026978s
googlenet 30 node(s), actual=5.59s, pred=2.843702554702759s
mobilenet_v3_large 30 node(s), actual=8.63s, pred=2.725402355194092s
resnext50_32x4d 30 node(s), actual=15.15s, pred=12.421133995056152s
efficientnet_b0 30 node(s), actual=13.69s, pred=3.5394604206085205s
efficientnet_b2 30 node(s), actual=21.43s, pred=9.64121150970459s
efficientnet_b4 30 node(s), actual=39.86s, pred=30.79716682434082s
efficientnet_b7 30 node(s), actual=108.38s, pred=196.2703857421875s
regnet_y_800mf 30 node(s), actual=5.59s, pred=4.555730819702148s
regnet_y_8gf 30 node(s), actual=19.85s, pred=39.341583251953125s
regnet_y_32gf 30 node(s), actual=60.25s, pred=212.01112365722656s
regnet_x_1_6gf 30 node(s), actual=6.95s, pred=5.670960903167725s
regnet_x_8gf 30 node(s), actual=15.92s, pred=35.25986099243164s
regnet_x_32gf 30 node(s), actual=50.37s, pred=118.34789276123047s
vgg16 28 node(s), actual=22.52s, pred=69.85382843017578s
densenet161 28 node(s), actual=20.48s, pred=50.60960388183594s
mobilenet_v2 28 node(s), actual=7.64s, pred=1.2057944536209106s
mobilenet_v3_small 28 node(s), actual=5.0s, pred=0.8207816481590271s
wide_resnet50_2 28 node(s), actual=32.54s, pred=44.24153518676758s
efficientnet_b1 28 node(s), actual=21.65s, pred=8.133718490600586s
efficientnet_b3 28 node(s), actual=29.43s, pred=15.175103187561035s
efficientnet_b6 28 node(s), actual=78.8s, pred=101.65255737304688s
regnet_y_400mf 28 node(s), actual=5.21s, pred=3.542290687561035s
regnet_y_1_6gf 28 node(s), actual=9.58s, pred=15.548686027526855s
regnet_y_16gf 28 node(s), actual=38.5s, pred=98.74420166015625s
regnet_x_400mf 28 node(s), actual=4.91s, pred=4.13825798034668s
regnet_x_3_2gf 28 node(s), actual=9.92s, pred=13.4276704788208s
regnet_x_16gf 28 node(s), actual=27.79s, pred=49.24298095703125s
resnet18 26 node(s), actual=9.27s, pred=2.5445773601531982s
squeezenet1_0 26 node(s), actual=2.4s, pred=0.16104131937026978s
googlenet 26 node(s), actual=6.23s, pred=2.843702554702759s
mobilenet_v3_large 26 node(s), actual=9.05s, pred=2.725402355194092s
resnext50_32x4d 26 node(s), actual=17.56s, pred=12.421133995056152s
efficientnet_b0 26 node(s), actual=15.3s, pred=3.5394604206085205s
efficientnet_b2 26 node(s), actual=24.2s, pred=9.64121150970459s
efficientnet_b4 26 node(s), actual=46.7s, pred=30.79716682434082s
efficientnet_b7 26 node(s), actual=125.82s, pred=196.2703857421875s
regnet_y_800mf 26 node(s), actual=6.1s, pred=4.555730819702148s
regnet_y_8gf 26 node(s), actual=22.94s, pred=39.341583251953125s
regnet_y_32gf 26 node(s), actual=72.23s, pred=212.01112365722656s
regnet_x_1_6gf 26 node(s), actual=7.98s, pred=5.670960903167725s
regnet_x_8gf 26 node(s), actual=18.4s, pred=35.25986099243164s
regnet_x_32gf 26 node(s), actual=57.85s, pred=118.34789276123047s

# ~250 samples, 50-50 train-test split, 1-20 nodes, 31 unique architectures
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 0.926 (123 test samples)
resnet18 6 node(s), actual=40.36s, pred=39.75927734375s
resnet18 14 node(s), actual=17.42s, pred=17.86767578125s
squeezenet1_0 1 node(s), actual=60.3s, pred=60.12890625s
squeezenet1_0 8 node(s), actual=8.82s, pred=8.510986328125s
squeezenet1_0 16 node(s), actual=4.75s, pred=4.706787109375s
alexnet 2 node(s), actual=94.59s, pred=96.014404296875s
alexnet 10 node(s), actual=21.86s, pred=21.74993896484375s
alexnet 18 node(s), actual=13.38s, pred=13.45849609375s
vgg16 4 node(s), actual=166.72s, pred=164.39166259765625s
vgg16 12 node(s), actual=59.3s, pred=58.90324401855469s
vgg16 20 node(s), actual=37.52s, pred=37.792388916015625s
densenet161 4 node(s), actual=151.04s, pred=148.84130859375s
densenet161 8 node(s), actual=77.25s, pred=75.519775390625s
googlenet 3 node(s), actual=52.03s, pred=52.228515625s
googlenet 7 node(s), actual=23.56s, pred=23.0146484375s
shufflenet_v2_x1_0 2 node(s), actual=97.55s, pred=96.603515625s
shufflenet_v2_x1_0 6 node(s), actual=32.56s, pred=32.87060546875s
mobilenet_v2 1 node(s), actual=240.76s, pred=238.5517578125s
mobilenet_v2 5 node(s), actual=48.13s, pred=48.179443359375s
mobilenet_v2 20 node(s), actual=12.11s, pred=12.19775390625s
mobilenet_v3_large 4 node(s), actual=68.97s, pred=68.706787109375s
mobilenet_v3_large 8 node(s), actual=34.79s, pred=34.658447265625s
mobilenet_v3_small 4 node(s), actual=39.24s, pred=38.9798583984375s
mobilenet_v3_small 8 node(s), actual=20.26s, pred=19.488037109375s
resnext50_32x4d 4 node(s), actual=118.47s, pred=117.16455078125s
resnext50_32x4d 8 node(s), actual=60.59s, pred=59.329345703125s
resnet18 4 node(s), actual=58.88s, pred=58.886474609375s
resnet18 12 node(s), actual=20.55s, pred=20.60595703125s
resnet18 20 node(s), actual=13.22s, pred=12.9366455078125s
squeezenet1_0 6 node(s), actual=11.77s, pred=11.03857421875s
squeezenet1_0 14 node(s), actual=5.39s, pred=5.2509765625s
alexnet 1 node(s), actual=182.95s, pred=187.949951171875s
alexnet 8 node(s), actual=26.3s, pred=26.410400390625s
alexnet 16 node(s), actual=14.42s, pred=14.7545166015625s
vgg16 2 node(s), actual=318.45s, pred=322.4132080078125s
vgg16 10 node(s), actual=69.62s, pred=69.456787109375s
vgg16 18 node(s), actual=41.38s, pred=41.311248779296875s
densenet161 3 node(s), actual=197.37s, pred=197.68798828125s
densenet161 7 node(s), actual=87.5s, pred=85.998046875s
googlenet 2 node(s), actual=77.18s, pred=77.6728515625s
googlenet 6 node(s), actual=26.82s, pred=26.67333984375s
shufflenet_v2_x1_0 1 node(s), actual=191.7s, pred=191.375s
shufflenet_v2_x1_0 5 node(s), actual=39.84s, pred=39.26318359375s
shufflenet_v2_x1_0 20 node(s), actual=10.06s, pred=10.456787109375s
mobilenet_v2 4 node(s), actual=60.15s, pred=60.151611328125s
mobilenet_v2 8 node(s), actual=30.46s, pred=30.19970703125s
mobilenet_v3_large 3 node(s), actual=90.46s, pred=91.370849609375s
mobilenet_v3_large 7 node(s), actual=39.88s, pred=39.5263671875s
mobilenet_v3_small 3 node(s), actual=52.39s, pred=51.94091796875s
mobilenet_v3_small 7 node(s), actual=22.97s, pred=22.276123046875s
resnext50_32x4d 3 node(s), actual=159.15s, pred=155.68798828125s
resnext50_32x4d 7 node(s), actual=68.27s, pred=67.594970703125s
resnet18 18 node(s), actual=13.35s, pred=14.2152099609375s
resnet18 20 node(s), actual=12.56s, pred=12.9366455078125s
resnet18 20 node(s), actual=12.57s, pred=12.9366455078125s
vgg16 20 node(s), actual=34.17s, pred=37.792388916015625s
densenet161 20 node(s), actual=31.07s, pred=31.4976806640625s
mobilenet_v2 20 node(s), actual=11.97s, pred=12.19775390625s
mobilenet_v3_small 20 node(s), actual=8.02s, pred=7.76220703125s
wide_resnet50_2 20 node(s), actual=49.33s, pred=50.222900390625s
efficientnet_b1 20 node(s), actual=32.07s, pred=30.94921875s
efficientnet_b3 20 node(s), actual=44.87s, pred=45.6224365234375s
efficientnet_b6 20 node(s), actual=124.97s, pred=123.1986083984375s
regnet_y_400mf 20 node(s), actual=8.16s, pred=8.6829833984375s
regnet_y_1_6gf 20 node(s), actual=14.48s, pred=14.9832763671875s
regnet_y_16gf 20 node(s), actual=56.21s, pred=59.4091796875s
regnet_x_400mf 20 node(s), actual=7.71s, pred=8.0418701171875s
regnet_x_3_2gf 20 node(s), actual=15.42s, pred=14.9549560546875s
regnet_x_16gf 20 node(s), actual=42.25s, pred=42.875732421875s
resnet18 18 node(s), actual=14.01s, pred=14.2152099609375s
squeezenet1_0 18 node(s), actual=4.06s, pred=4.28271484375s
googlenet 18 node(s), actual=9.46s, pred=9.573974609375s
mobilenet_v3_large 18 node(s), actual=15.68s, pred=15.7152099609375s
resnext50_32x4d 18 node(s), actual=27.21s, pred=27.170654296875s
efficientnet_b0 18 node(s), actual=24.81s, pred=25.1319580078125s
efficientnet_b2 18 node(s), actual=38.01s, pred=38.484130859375s
efficientnet_b4 18 node(s), actual=75.55s, pred=75.3514404296875s
efficientnet_b7 18 node(s), actual=201.01s, pred=196.8533935546875s
regnet_y_800mf 18 node(s), actual=9.66s, pred=9.8131103515625s
regnet_y_8gf 18 node(s), actual=34.78s, pred=35.3203125s
regnet_y_32gf 18 node(s), actual=110.62s, pred=108.459228515625s
regnet_x_1_6gf 18 node(s), actual=12.01s, pred=11.802734375s
regnet_x_8gf 18 node(s), actual=29.54s, pred=29.21435546875s
regnet_x_32gf 18 node(s), actual=88.46s, pred=88.251953125s
vgg16 16 node(s), actual=43.1s, pred=45.70941162109375s
densenet161 16 node(s), actual=39.36s, pred=38.836669921875s
mobilenet_v2 16 node(s), actual=15.68s, pred=15.1993408203125s
mobilenet_v3_small 16 node(s), actual=9.69s, pred=9.718017578125s
wide_resnet50_2 16 node(s), actual=62.55s, pred=63.294189453125s
efficientnet_b1 16 node(s), actual=40.15s, pred=41.935546875s
efficientnet_b3 16 node(s), actual=58.4s, pred=56.3941650390625s
efficientnet_b6 16 node(s), actual=154.52s, pred=156.6328125s
regnet_y_400mf 16 node(s), actual=10.44s, pred=10.3875732421875s
regnet_y_1_6gf 16 node(s), actual=18.47s, pred=18.2137451171875s
regnet_y_16gf 16 node(s), actual=73.99s, pred=73.1002197265625s
regnet_x_400mf 16 node(s), actual=9.89s, pred=9.8720703125s
regnet_x_3_2gf 16 node(s), actual=18.54s, pred=18.652099609375s
regnet_x_16gf 16 node(s), actual=53.82s, pred=53.0792236328125s
resnet18 14 node(s), actual=17.78s, pred=17.86767578125s
squeezenet1_0 14 node(s), actual=5.2s, pred=5.2509765625s
googlenet 14 node(s), actual=11.79s, pred=12.019775390625s
mobilenet_v3_large 14 node(s), actual=19.93s, pred=20.04638671875s
resnext50_32x4d 14 node(s), actual=34.45s, pred=34.5224609375s
efficientnet_b0 14 node(s), actual=32.26s, pred=32.01806640625s
efficientnet_b2 14 node(s), actual=50.23s, pred=49.228759765625s
efficientnet_b4 14 node(s), actual=95.7s, pred=93.3076171875s
efficientnet_b7 14 node(s), actual=250.51s, pred=251.254638671875s
regnet_y_800mf 14 node(s), actual=12.36s, pred=12.2584228515625s
regnet_y_8gf 14 node(s), actual=44.72s, pred=45.3260498046875s
regnet_y_32gf 14 node(s), actual=139.55s, pred=139.9835205078125s
regnet_x_1_6gf 14 node(s), actual=14.81s, pred=16.68115234375s
regnet_x_8gf 14 node(s), actual=37.14s, pred=38.7308349609375s
regnet_x_32gf 14 node(s), actual=113.57s, pred=110.87255859375s
vgg16 12 node(s), actual=56.64s, pred=58.90324401855469s
densenet161 12 node(s), actual=50.84s, pred=51.0662841796875s
mobilenet_v2 12 node(s), actual=20.51s, pred=20.2010498046875s
mobilenet_v3_small 12 node(s), actual=13.12s, pred=12.9765625s
wide_resnet50_2 12 node(s), actual=82.99s, pred=85.07763671875s
efficientnet_b1 12 node(s), actual=56.88s, pred=60.2452392578125s
efficientnet_b3 12 node(s), actual=72.54s, pred=74.345458984375s
efficientnet_b6 12 node(s), actual=199.31s, pred=212.3548583984375s
regnet_y_400mf 12 node(s), actual=13.67s, pred=13.227783203125s
regnet_y_1_6gf 12 node(s), actual=23.7s, pred=23.5966796875s
done

# ~60 samples, 50-50 train-test split, 1-20 nodes, 6 unique architectures
TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 0.884 (31 test samples)
resnet18 1 node(s), actual=229.6s, pred=228.04019165039062s
resnet18 4 node(s), actual=58.88s, pred=59.209129333496094s
resnet18 8 node(s), actual=30.45s, pred=30.249691009521484s
resnet18 12 node(s), actual=20.55s, pred=20.544422149658203s
resnet18 16 node(s), actual=16.28s, pred=15.682016372680664s
resnet18 20 node(s), actual=13.22s, pred=12.761444091796875s
squeezenet1_0 2 node(s), actual=30.89s, pred=32.18608093261719s
squeezenet1_0 6 node(s), actual=11.77s, pred=11.415771484375s
squeezenet1_0 10 node(s), actual=7.15s, pred=7.061561584472656s
squeezenet1_0 14 node(s), actual=5.39s, pred=5.175056457519531s
squeezenet1_0 18 node(s), actual=4.12s, pred=4.121696472167969s
alexnet 1 node(s), actual=182.95s, pred=182.08969116210938s
alexnet 4 node(s), actual=49.46s, pred=49.398841857910156s
alexnet 8 node(s), actual=26.3s, pred=26.46276092529297s
alexnet 12 node(s), actual=18.66s, pred=18.765275955200195s
alexnet 16 node(s), actual=14.42s, pred=14.90676498413086s
alexnet 20 node(s), actual=12.33s, pred=12.588532447814941s
vgg16 2 node(s), actual=318.45s, pred=324.0238952636719s
vgg16 6 node(s), actual=112.34s, pred=112.71643829345703s
vgg16 10 node(s), actual=69.62s, pred=70.25479125976562s
vgg16 14 node(s), actual=52.78s, pred=52.03653335571289s
vgg16 18 node(s), actual=41.38s, pred=41.90997314453125s
densenet161 1 node(s), actual=588.02s, pred=580.3199462890625s
densenet161 3 node(s), actual=197.37s, pred=198.00912475585938s
densenet161 5 node(s), actual=119.94s, pred=120.74636840820312s
densenet161 7 node(s), actual=87.5s, pred=87.55205535888672s
densenet161 20 node(s), actual=32.13s, pred=33.50675582885742s
googlenet 2 node(s), actual=77.18s, pred=78.51661682128906s
googlenet 4 node(s), actual=39.6s, pred=39.84885025024414s
googlenet 6 node(s), actual=26.82s, pred=26.751089096069336s
googlenet 8 node(s), actual=20.43s, pred=20.163124084472656s

