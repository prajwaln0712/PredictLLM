# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Trains and evaluates regression models to predict different properties of architectures.

Example:

    # To run this experiment on CIFAR-10 using our GHN-2:
    python experiments/property_prediction.py cifar10 ./checkpoints/ghn2_cifar10.pt

"""
import pickle
import numpy as np
import sys, os
import json
import torchvision
from tqdm import tqdm
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import kendalltau
from ppuda.ghn.nn import GHN
from ppuda.deepnets1m.loader import DeepNets1M
from ppuda.deepnets1m.net import Network
from ppuda.ghn.nn import GHN2
from ppuda.utils import capacity, adjust_net, infer
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from time import time
import copy

# dataset = sys.argv[1]  # cifar10, imagenet
# ckpt = sys.argv[2]          # GHN checkpoint path
# unseen_arch = None
dataset = 'cifar10'
# dataset = 'imagenet'
gpu = '_gpu'

json_file = f'./predictml/results_{dataset}{gpu}.json'
ckpt = f'./checkpoints/ghn2_{dataset}.pt'
ghn_device = 'cpu'  # little benefit of cuda in this experiment
is_imagenet = dataset == 'imagenet'
embeddings_file = f'./predictml/cached_embeddings_{dataset}.pkl'
unseen_archs = ['resnet18', 'densenet161', 'efficientnet_b0', 'mobilenet_v2', 'mobilenet_v3_large',
                'mobilenet_v3_small', 'regnet_x_16gf']
unseen_archs = [] #makes no update to unseen arch splits
ratios = range(2,3)
ratios = [] #makes no update to different splitting ratios

# exclude models that currently ghn can not preprocess
blacklisted_models = ['convnext_tiny', 'convnext_small', 'convnext_base', 'convnext_large']
# whitelisted_models = ['mobilenet_v2']
whitelisted_models = ['densenet161', 'efficientnet_b0', 'googlenet', 'mobilenet_v2', 'resnet18', 'resnext50_32x4d', 'shufflenet_v2_x1_0', 'squeezenet', 'vgg16', 'wide_resnet50_2']

grid_search_params = {
        'kernel': ['rbf'],
        'C': [1, 10, 50, 10 ** 2, 2 * 10 ** 2, 5 * 10 ** 2, 10 ** 3],
        'gamma': ['auto', 0.05, 0.1, 0.2, 0.5],
        'epsilon': [0.05, 0.1, 0.2]
    }


def main():
    # tic = time()

    original_results, results = load_json_file()

    # # optional
    # # go over key to see if it correctly read entries from file
    # key = 'cifar10'
    # for k, experiment in results[key].items():
    #     arch = experiment['model']
    #     time = experiment['time']
    #     nodes = experiment['nodes']
    #     if arch in whitelisted_models:
    #         print(f'arch: {arch}, time: {time}, n_servers: {nodes}')
    # return 0

    cached_embeddings = load_cached_embeddings()
    remove_blacklisted_archs(results)
    # select_whitelisted_archs(results)

    # previously seen archs
    ids, y_test, y_train = generate_splits_with_ratio_and_prefix(results, ratio=4000, prefix='', test_entries=[8,16])
    x_test_names, x_test_archs, x_test_envs, x_tests, x_trains = generate_features(cached_embeddings, results)
    train_models(ids, results, x_test_names, x_test_archs, x_test_envs, x_tests, x_trains, y_test, y_train, 'test', verbose=False)

    # different splitting ratios
    # for ratio in ratios:
    #     ids, y_test, y_train = generate_splits_with_ratio_and_prefix(results, ratio=ratio, prefix=str(ratio), test_entries=[])
    #     x_test_names, x_test_archs, x_test_envs, x_tests, x_trains = generate_features(cached_embeddings, results, str(ratio)+'-train', str(ratio)+'-test')
    #     train_models(ids, results, x_test_names, x_test_archs, x_test_envs, x_tests, x_trains, y_test, y_train, str(ratio)+'-test', verbose=False)

    # unseen archs
    # for j, unseen_arch in enumerate(unseen_archs):
    #     ids, y_test, y_train = generate_unseen_splits(results, unseen_arch)
    #     x_test_names, x_test_archs, x_test_envs, x_tests, x_trains = generate_features(cached_embeddings, results, unseen_arch+'-train', unseen_arch+'-test')
    #     train_models(ids, results, x_test_names, x_test_archs, x_test_envs, x_tests, x_trains, y_test, y_train, unseen_arch+'-test', verbose=False)

    # save predictions to the file
    update_json_file(original_results, results)
    print('\ndone')
    # print(f'{whitelisted_models[0]}: {(time() - tic):.2f}')


def get_embeddings(archs=["resnet18"], cached_embeddings={}):
    num_classes = 10 if dataset == 'cifar10' else 1000
    ghn = GHN2(dataset)
    x = []
    times = []

    for arch in tqdm(archs):
        # ignore auxiliary outputs for googlenet
        kw_args = {'aux_logits': False, 'init_weights': False} if arch == 'googlenet' else {}

        if arch in cached_embeddings:
            embedding = cached_embeddings[arch]
        else:
            tic = time()
            if arch in ['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'efficientnet_b3', 'efficientnet_b4',
                        'efficientnet_b5', 'efficientnet_b6', 'efficientnet_b7', 'regnet_y_400mf', 'regnet_y_800mf',
                        'regnet_y_1_6gf', 'regnet_y_8gf', 'regnet_y_16gf', 'regnet_y_32gf', 'regnet_x_400mf',
                        'regnet_x_1_6gf', 'regnet_x_3_2gf', 'regnet_x_8gf', 'regnet_x_16gf', 'regnet_x_32gf']:
                model = ghn(eval('torchvision.models.%s(num_classes=%d, **kw_args)' % (arch, num_classes)))
                embedding = ghn(model, return_embeddings=True)[1].mean(0, keepdim=True).data.cpu().numpy()
                cached_embeddings[arch] = embedding
                # params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                # print(f'{arch}: {params} parameters')
            else:
                model = ghn(adjust_net(eval('torchvision.models.%s(num_classes=%d, **kw_args)' % (arch, num_classes)),
                                       large_input=is_imagenet))
                embedding = ghn(model, return_embeddings=True)[1].mean(0, keepdim=True).data.cpu().numpy()
                cached_embeddings[arch] = embedding
                # params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                # print(f'{arch}: {params} parameters')
            times.append(time() - tic)

        x.append(embedding)

    # update cached embeddings
    with open(embeddings_file, 'wb') as f:
        pickle.dump(cached_embeddings, f)

    print(f'embedding generation time, mean: {np.mean(times):.2f}s, std: {np.std(times):.2f}s') if len(times)!=0 else None

    x = np.concatenate(x)

    return x


def generate_unseen_splits(results, unseen_arch):
    ids, val_targets, test_targets, results[unseen_arch+'-train'], results[unseen_arch+'-test'] = [], [], [], {}, {}
    results[unseen_arch + '-test'] = {key: val.copy() for key, val in results[dataset].items() if
                                      val['model'] == unseen_arch}
    results[unseen_arch + '-train'] = {key: val for i, (key, val) in enumerate(results[dataset].items()) if
                                       val['model'] != unseen_arch}
    ids = [id for id in results[unseen_arch + '-test'].keys()]
    test_targets = [entry['time'] for entry in results[unseen_arch + '-test'].values()]
    val_targets = [entry['time'] for i, entry in enumerate(results[dataset].values()) if
                   entry['model'] != unseen_arch]
    y_test = np.array(test_targets)
    y_train = np.array(val_targets)
    return ids, y_test, y_train


def remove_blacklisted_archs(results):
    # removes blacklisted architectures
    results[dataset] = {key: val for key, val in results[dataset].items() if val['model'] not in blacklisted_models}


def select_whitelisted_archs(results):
    results[dataset] = {key: val for key, val in results[dataset].items() if val['model'] in whitelisted_models}


def train_models(ids, results, x_names, x_test_archs, x_test_envs, x_tests, x_trains, y_test, y_train, test_key='test', verbose=True):
    for i, (x_train, x_test) in enumerate(zip(x_trains, x_tests)):
        models = []
        model_names = ['svr', 'lr', 'svr-default', 'poly2', 'mlp5']
        # model_names = ['poly2']

        # Find the best hyperparameters of SVR on the training set using cross-validation
        seeds = [0]  # seeds = [0, 1, 2, 3, None]
        for seed in seeds:
            if seed is not None:
                np.random.seed(seed)
                ind_rand = np.random.permutation(len(x_train))
            else:
                ind_rand = np.arange(len(x_train))
        clf = GridSearchCV(SVR(), grid_search_params, cv=5, n_jobs=4)
        clf.fit(x_train[ind_rand], y_train[ind_rand])

        models.append(SVR(**clf.best_params_).fit(x_train, y_train))
        models.append(LinearRegression().fit(x_train, y_train))
        models.append(SVR().fit(x_train, y_train))
        models.append(
            Pipeline([('poly', PolynomialFeatures(degree=2)), ('linear', LinearRegression(fit_intercept=False))]))
        models.append(MLPRegressor(hidden_layer_sizes=(5,)))
        # prefix = "unseen-"+unseen_arch if unseen_arch != None else x_names[i]
        prefix = x_names[i]

        for i, model in enumerate(models):
            model = model.fit(x_train, y_train)
            # print(model.named_steps['linear'].coef_)
            # y_pred = model.predict(x_test)
            y_pred = []
            # times = []
            for j, (x, y) in enumerate(zip(x_test, y_test)):
                # tic = time()
                pred = model.predict(x.reshape(1, -1))
                # times.append(time() - tic)
                y_pred.append(pred)
                results[test_key][ids[j]][prefix + model_names[i]] = f'{pred[0]:.2f}'
            y_pred = np.array(y_pred).flatten()
            # print(f'{prefix + model_names[i]} prediction time, mean: {np.mean(times):.4f}s, std: {np.std(times):.4f}s')
            # print(f'{times} {len(times)}')

            # score = kendalltau(y_test, y_pred)[0]  # rank correlation between prediction and test
            score = mean_squared_error(y_test, y_pred)
            sk_mae = mean_absolute_error(y_test, y_pred)
            ae = np.abs(np.array(y_test) - np.array(y_pred))
            mae = np.mean(ae)
            mstd = np.std(ae)
            mmax = np.mean(np.max(y_test))

            print(
                f'{prefix + model_names[i]}: mae={sk_mae:.3f}/{mae:.3f}, mstd={mstd:.3f}, mmax={mmax:.3f}, n_test_samples={len(y_test)}')

            ##########################################################
            # if verbose, print the result for each sample
            ##########################################################
            if verbose:
                for i in range(0, x_test.shape[0]):
                    print(
                        f'{x_test_archs[i]} {1 / x_test_envs[i][0]:.0f} node(s), actual={y_test[i]}s, pred={y_pred[i]:.2f}s')

            # print('\nResults for all seeds: {:.3f} +- {:.3f}'.format(np.mean(scores), np.std(scores)))

            # x = np.concatenate((x_train, x_test))
            # print('Retrain the regression model on {} examples'.format(len(x)))
            # model = SVR(**clf.best_params_).fit(x, np.concatenate((y_train, y_test)))  # using the best params found with seed=None

            # # Find the best (in the sense of a given property) architecture in the Search split with 100k architectures
            # y_pred = model.predict(x_search)
            # best_arch = np.argmax(y_pred)
            # print('Architecture with the best {} (prediction={:.3f}) in the SEARCH split is {} ({} test samples)'.format(
            #     prop.upper(), y_pred[best_arch], best_arch, len(y_pred)))

            # the best (in the sense of a given property) architecture can be trained by running (see vision/train_net.py for more examples):
            # python vision/train_net.py --split search --arch $best_arch


def generate_splits(results):
    ids, val_targets, test_targets, results['train'], results['test'] = [], [], [], {}, {}
    for i, (id, entry) in enumerate(results[dataset].items()):
        # previously seen 12,24,36 node entries will be in the testing
        # if i % 2 == 0 and entry['nodes'] != 12 and entry['nodes'] != 24 and entry['nodes'] != 36:
        #     val_targets.append(entry['time'])
        #     results['train'][id] = entry
        # else:
        #     test_targets.append(entry['time'])
        #     results['test'][id] = entry
        #     ids.append(id)
        if entry['nodes'] == 12 or entry['nodes'] == 24 or entry['nodes'] == 36:
            test_targets.append(entry['time'])
            results['test'][id] = entry
            ids.append(id)
        elif i % 4 != 0:
            val_targets.append(entry['time'])
            results['train'][id] = entry
        else:
            test_targets.append(entry['time'])
            results['test'][id] = entry
            ids.append(id)
    y_train = np.array(val_targets)
    y_test = np.array(test_targets)
    return ids, y_test, y_train


def generate_splits_with_ratio_and_prefix(results, ratio=4, prefix='', test_entries=[12,24,36]):
    if prefix != '':
        prefix += '-'
    ids, val_targets, test_targets, results[prefix+'train'], results[prefix+'test'] = [], [], [], {}, {}
    for i, (id, entry) in enumerate(results[dataset].items()):
        if entry['nodes'] in test_entries:
            test_targets.append(entry['time'])
            results[prefix+'test'][id] = entry
            ids.append(id)
        elif id != '0' and i % ratio != 0:
            val_targets.append(entry['time'])
            results[prefix+'train'][id] = entry
        else:
            test_targets.append(entry['time'])
            results[prefix+'test'][id] = entry
            ids.append(id)
    y_train = np.array(val_targets)
    y_test = np.array(test_targets)
    return ids, y_test, y_train

def generate_features(cached_embeddings, results, train_key='train', test_key='test'):
    x_train_archs = [r['model'] for r in results[train_key].values()]
    x_train_envs = [[r["nodes"], r["mflop_per_node"], r["gbram_per_node"]] \
                    for r in results[train_key].values()]
    x_train_envs = np.array(x_train_envs, dtype=np.float32)
    x_train_envs = 1 / x_train_envs
    x_train_layers = [r['layers'] for r in results[train_key].values()]
    x_train_layers = np.array(x_train_layers, dtype=np.float32).reshape(-1, 1)
    x_train_parameters = [r['parameters'] for r in results[train_key].values()]
    x_train_parameters = np.array(x_train_parameters, dtype=np.float32).reshape(-1, 1)
    x_train_ghn2 = get_embeddings(x_train_archs, cached_embeddings)
    x_train_p = np.hstack([x_train_parameters, x_train_envs])  #######
    x_train_l = np.hstack([x_train_layers, x_train_envs])  #######
    x_train_g = np.hstack([x_train_ghn2, x_train_envs])  #######
    x_train_gl = np.hstack([x_train_ghn2, x_train_layers, x_train_envs])  #######
    x_train_gp = np.hstack([x_train_ghn2, x_train_parameters, x_train_envs])  #######
    x_train_glp = np.hstack([x_train_ghn2, x_train_layers, x_train_parameters, x_train_envs])  #######
    x_trains = [x_train_p, x_train_l, x_train_g, x_train_gl, x_train_gp, x_train_glp]
    # x_test = extract_graph_embeddings(DeepNets1M.loader(split='test', virtual_edges=virtual_edges, large_images=is_imagenet))
    x_test_archs = [r['model'] for r in results[test_key].values()]
    x_test_envs = [[r["nodes"], r["mflop_per_node"], r["gbram_per_node"]] \
                   for r in results[test_key].values()]
    x_test_envs = np.array(x_test_envs, dtype=np.float32)
    x_test_envs = 1 / x_test_envs
    x_test_layers = [r['layers'] for r in results[test_key].values()]
    x_test_layers = np.array(x_test_layers, dtype=np.float32).reshape(-1, 1)
    x_test_parameters = [r['parameters'] for r in results[test_key].values()]
    x_test_parameters = np.array(x_test_parameters, dtype=np.float32).reshape(-1, 1)
    x_test_ghn2 = get_embeddings(x_test_archs, cached_embeddings)
    x_test_p = np.hstack([x_test_parameters, x_test_envs])  #######
    x_test_l = np.hstack([x_test_layers, x_test_envs])  #######
    x_test_g = np.hstack([x_test_ghn2, x_test_envs])  #######
    x_test_gl = np.hstack([x_test_ghn2, x_test_layers, x_test_envs])  #######
    x_test_gp = np.hstack([x_test_ghn2, x_test_parameters, x_test_envs])  #######
    x_test_glp = np.hstack([x_test_ghn2, x_test_layers, x_test_parameters, x_test_envs])  #######
    x_tests = [x_test_p, x_test_l, x_test_g, x_test_gl, x_test_gp, x_test_glp]
    x_test_names = ['p-', 'l-', 'g-', 'gl-', 'gp-', 'glp-']
    # x_search = extract_graph_embeddings(DeepNets1M.loader(split='search', virtual_edges=virtual_edges, large_images=is_imagenet))
    # np.save(ckpt.replace('.pt', '_embed.npy'), np.concatenate((x_train, x_test, x_search)))
    return x_test_names, x_test_archs, x_test_envs, x_tests, x_trains


def update_json_file(original_results, results):
    original_results['train'] = results['train']
    original_results['test'] = results['test']
    for unseen_arch in unseen_archs:
        original_results[unseen_arch+'-train'] = results[unseen_arch+'-train']
        original_results[unseen_arch + '-test'] = results[unseen_arch + '-test']
    for ratio in ratios:
        original_results[str(ratio) + '-train'] = results[str(ratio) + '-train']
        original_results[str(ratio) + '-test'] = results[str(ratio) + '-test']

    with open(json_file, "w") as outfile:
        json.dump(original_results, outfile)


def load_json_file():
    with open(json_file, 'r') as f:
        original_results = json.load(f)
    results = copy.deepcopy(original_results)
    return original_results, results


def load_cached_embeddings():
    cached_embeddings = {}
    try:
        with open(embeddings_file, 'rb') as f:
            cached_embeddings = pickle.load(f)
    except:
        None

    return cached_embeddings


if __name__ == '__main__':
    main()
