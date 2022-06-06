archs = [ 'resnet18', 'densenet161', 'efficientnet_b0', 'mobilenet_v2', 'googlenet', \
           'resnext50_32x4d', 'shufflenet_v2_x1_0', 'squeezenet1_0', 'vgg16', 'wide_resnet50_2']


# resnet18
r = np.array([99.52, 102.36, 100.12, 100.54, 97.7, 102.77, 104.0, 98.79, 98.01, 116.43, 108.68, 103.75, 86.93, 89.06])
np.mean(r)
Out[12]: 100.61857142857143
np.std(r)
Out[13]: 6.994868381425728
## details
Fitting a model with  14  points
Prediction ratios are 99.52%, 102.36%, 100.12%, 100.54%, 97.7%, 102.77%, 104.0%, 98.79%, 98.01%, 116.43%, 108.68%, 103.75%, 86.93%, 89.06%

Machines, Predicted Time
4 58.69961131618994
8 30.169946296834603
12 20.66005795704949
16 15.905113787156937
20 13.052147285221404
24 11.15016961726438
28 9.791614140152221
32 8.772697532318103
36 7.980206837336009
40 7.346214281350336
44 6.827493099180239
48 6.395225447371824
52 6.029460511226244
56 5.715947708815745
60 5.444236613393314




# 10archs
import numpy as np
r = np.array([172.04, 167.17, 552.81, 62.74, 57.52, 56.07, 66.83, 253.29, 205.18, 166.13, 85.45, 174.23, 165.98, 159.92, 568.46, 55.85, 66.97, 253.16, 204.78, 167.07, 86.56, 167.67, 169.68, 558.91, 94.14, 57.75, 171.71, 41.73, 161.71, 243.09, 84.58, 67.53, 161.81, 60.22, 561.92, 67.09, 244.86, 166.3, 86.57, 41.1, 91.91, 72.78, 217.92, 50.3, 191.43, 284.94, 98.23, 77.76, 177.59, 176.23, 252.68, 93.98, 146.44, 59.91, 557.81, 68.8, 243.53, 213.38, 80.31, 36.99, 122.43, 552.06, 112.73, 58.36, 204.96, 36.28, 145.53, 57.44, 519.11, 66.02, 230.35, 195.5, 78.81, 34.87, 116.06, 64.94])
np.mean(r)
Out[8]: 167.6967105263158
np.std(r)
Out[9]: 139.2698690293149
## details
Fitting a model with  76  points
Prediction ratios are 172.04%, 167.17%, 552.81%, 62.74%, 57.52%, 56.07%, 66.83%, 253.29%, 205.18%, 166.13%, 85.45%, 174.23%, 165.98%, 159.92%, 568.46%, 55.85%, 66.97%, 253.16%, 204.78%, 167.07%, 86.56%, 167.67%, 169.68%, 558.91%, 94.14%, 57.75%, 171.71%, 41.73%, 161.71%, 243.09%, 84.58%, 67.53%, 161.81%, 60.22%, 561.92%, 67.09%, 244.86%, 166.3%, 86.57%, 41.1%, 91.91%, 72.78%, 217.92%, 50.3%, 191.43%, 284.94%, 98.23%, 77.76%, 177.59%, 176.23%, 252.68%, 93.98%, 146.44%, 59.91%, 557.81%, 68.8%, 243.53%, 213.38%, 80.31%, 36.99%, 122.43%, 552.06%, 112.73%, 58.36%, 204.96%, 36.28%, 145.53%, 57.44%, 519.11%, 66.02%, 230.35%, 195.5%, 78.81%, 34.87%, 116.06%, 64.94%

Machines, Predicted Time
4 100.2522434455108
8 50.5149154552836
12 34.10860333966484
16 26.035045192698202
20 21.294588633192404
24 18.220682867417022
28 16.099091840916174
32 14.572697526461901
36 13.443101020038682
40 12.591262979237204
44 11.94143109525153
48 11.443103828877714
52 11.06131857605148
56 10.771102048155488
60 10.554140500203692


# experimental design
Machines, Cores, InputFraction, Partitions, Weight (1,100,100,100,2)
1, 2, 0.062105, 7, 0.731909
13, 26, 0.270526, 28, 0.722489
16, 32, 0.322632, 33, 0.702629
50, 100, 1.000000, 100, 0.589755

Machines, Cores, InputFraction, Partitions, Weight (1,10,100,100,2)
2, 4, 0.038421, 4, 1.000000
5, 10, 0.095263, 10, 1.000000
3, 6, 0.057368, 6, 1.000000
1, 2, 0.019474, 2, 1.000000

Machines, Cores, InputFraction, Partitions, Weight (1,10,100,40,1)
4, 4, 0.038421, 4, 1.000000
10, 10, 0.095263, 10, 1.000000
4, 4, 0.043158, 5, 1.000000
4, 4, 0.047895, 5, 1.000000
1, 1, 0.014737, 2, 0.999999
1, 1, 0.010000, 1, 0.999999
10, 10, 0.100000, 10, 0.915890
3, 3, 0.028947, 3, 0.521453
5, 5, 0.047895, 5, 0.343476

/opt/homebrew/Caskroom/miniforge/base/envs/py39/bin/python /Users/ecl7037/code/ernest/predictor.py examples/rcv1-parsed.csv
Fitting a model with  7  points
Prediction ratios are 101.17%, 100.32%, 101.9%, 97.19%, 98.33%, 100.1%, 101.37%

Machines, Predicted Time
4 44.65156401660504
8 25.47772952485397
12 19.36348048998492
16 16.44128329933714
20 14.768229819839858
24 13.706163686546175
28 12.985539303567245
32 12.47353120693744
36 12.097420547781237
40 11.814216554063579
44 11.596967663516333
48 11.427976305185515
52 11.295176996120643
56 11.19008469678917
60 11.106574594519461


# graphs

scenario 1: same workload
- same workload could be emulated by sticking to a single NN arch, so we could compare PredictML to Ernest
- ernest would be fed with same split as PredictML
- expected to perform similarly
- takeaway: after trained, PredictML never need to see the same workload again to be able to predict, while
ernest would need to see it again because it treat workloads as blackboxes 

scenario 2: more general, varying workloads
- different workloads Ernest will perform poorly or require re-training
- predictML only needs training for a given NN arch one time

graph x: evolving accuracy over splits
- show different split results

graph w: different datasets and its influence, or integrate diff datasets in the same graphs we already have


tentative graph y: accurate heterogeneous representation of a cluster compute capacity
- this is affected by network, different cpus, gpus, etc
- are we able to generate this data? probably not for the paper?



