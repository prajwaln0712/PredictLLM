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

def main():
    dataset = sys.argv[1]       # cifar10, imagenet
    ckpt = sys.argv[2]          # GHN checkpoint path
    ghn_device = 'cpu'          # little benefit of cuda in this experiment
    is_imagenet = dataset == 'imagenet'
    unseen_arch = None
    # unseen_arch = 'resnet18'
    # unseen_arch = 'densenet161'
    # unseen_arch = 'efficientnet_b0'
    # unseen_arch = 'mobilenet_v2'
    # unseen_arch = 'mobilenet_v3_large'
    # unseen_arch = 'mobilenet_v3_small'
    # unseen_arch = 'regnet_x_16gf'

    # exclude problematic models
    blacklisted_models = ['convnext_tiny', 'convnext_small', 'convnext_base', 'convnext_large']

    with open('./predictml/results_%s.json' % dataset, 'r') as f:
        original_results = json.load(f)
    results = original_results.copy()

    cached_embeddings = {}
    try:
        with open('./predictml/cached_embeddings.pkl', 'rb') as f:
            cached_embeddings = pickle.load(f)
    except:
        None

    # main loop
    # the main loop is currently doing a single iteration
    properties = {}
    ids = []
    # for prop in ['val_acc', 'val_acc_noise', 'time', 'converge_time']:
    for prop in ['time']:
        properties[prop] = {}
        # for split in ['tailorml_val', 'tailorml_test']:
        # for split in ['tailorml_val']:
        results['train'], results['test'] = {}, {}
        val_targets, test_targets = [], []

        # populate test split with unseen architecture samples
        if unseen_arch is not None:
            results['test'] = {key: val for key, val in results['tailorml_val'].items() if val['model'] == unseen_arch}
            test_targets = [entry['time'] for entry in results['test'].values()]
            ids = [id for id in results['test'].keys()]

        # filter (out) specific architectures, e.g. removes blacklisted ones
        results['tailorml_val'] = {key: val for key, val in results['tailorml_val'].items() if val['model'] not in blacklisted_models}
        # results['tailorml_val'] = {key: val for key, val in results['tailorml_val'].items() if val['model'] == 'alexnet'}

        # half of the split goes to training
        # other half goes to testing if no unseen architecture is specified
        for i, (id, entry) in enumerate(results['tailorml_val'].items()):
            if unseen_arch is None:
                if i % 2 == 0 and entry['nodes'] != 12 and entry['nodes'] != 24 and entry['nodes'] != 36:
                    val_targets.append(entry['time'])
                    results['train'][id] = entry
                else:
                    test_targets.append(entry['time'])
                    results['test'][id] = entry
                    ids.append(id)
            else:
                if i % 2 == 0:
                    # training split will be all even samples that are not the unseen one (that will be the test)
                    # testing split will be the unseen architecture samples in this case
                    if entry['model'] != unseen_arch:
                        val_targets.append(entry['time'])
                        results['train'][id] = entry

        properties[prop]['train'] = np.array(val_targets)
        properties[prop]['test'] = np.array(test_targets)

        # this was used before to load graph embeddings from cache, not working correctly because we have different
        # splitting, e.g. for unseen archs, every experiment is a different split
        n_train = len(properties['time']['train'])
        # cache_file = ckpt.replace('.pt', '_embed.npy')  # file with graph embeddings
        # if os.path.exists(cache_file):
        # if False:
        #     print('\nloading graph embeddings from the cache: %s' % cache_file)
        #     x = np.load(cache_file)
        #     x_train, x_test, x_search = x[:n_train], x[n_train:n_train*2], x[n_train*2:]
        # else:
        #     ghn = GHN.load(ckpt, debug_level=0, device='cpu', verbose=True)
        #     virtual_edges = 50 if ghn.ve else 1  # default values

        def extract_graph_embeddings(graphs_queue):
            x = []
            for graphs in tqdm(graphs_queue):
                assert len(graphs) == 1, ('only one architecture per batch is supported in the evaluation mode', len(graphs))
                net_args, net_idx = graphs.net_args[0], graphs.net_inds[0]

                model = Network(num_classes=1000 if is_imagenet else 10,
                                is_imagenet_input=is_imagenet,
                                **net_args).eval()
                x.append(ghn(model, graphs.to_device(ghn_device), return_embeddings=True)[1].mean(0, keepdim=True).data.cpu().numpy())
            x = np.concatenate(x)
            return x

        # generating embeddings:
        # dataset = sys.argv[1].lower()  # imagenet, cifar10
        # arch = sys.argv[2].lower()  # resnet50, wide_resnet101_2, etc.
        def get_embeddings(archs = ["resnet18"]):
            dataset = "cifar10"
            num_classes = 10
            ghn = GHN2(dataset)
            x = []
            times = []

            for arch in tqdm(archs):
                # ignore auxiliary outputs
                kw_args = {'aux_logits': False, 'init_weights': False} if arch == 'googlenet' else {}

                # if arch in blacklisted_models:
                #     embedding = None

                if arch in cached_embeddings:
                    embedding = cached_embeddings[arch]
                else:
                    tic = time()
                    if arch in ['efficientnet_b0','efficientnet_b1','efficientnet_b2','efficientnet_b3','efficientnet_b4','efficientnet_b5','efficientnet_b6','efficientnet_b7','regnet_y_400mf','regnet_y_800mf','regnet_y_1_6gf', 'regnet_y_8gf', 'regnet_y_16gf', 'regnet_y_32gf', 'regnet_x_400mf', 'regnet_x_1_6gf', 'regnet_x_3_2gf', 'regnet_x_8gf', 'regnet_x_16gf', 'regnet_x_32gf']:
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
                    times.append(time()-tic)

                x.append(embedding)

            # update cached embeddings
            with open('./predictml/cached_embeddings.pkl', 'wb') as f:
                pickle.dump(cached_embeddings, f)

            print(f'embedding generation time, mean: {np.mean(times):.2f}s, std: {np.std(times):.2f}s')
            x = np.concatenate(x)

            return x


        # print('\nextracting graph embeddings')

        # x_train = extract_graph_embeddings(DeepNets1M.loader(split='val', virtual_edges=virtual_edges, large_images=is_imagenet))
        x_train_archs = [r['model'] for r in results['train'].values()]
        x_train_envs = [[r["nodes"], r["mflop_per_node"], r["gbram_per_node"]] \
                        for r in results['train'].values()]
        x_train_envs = np.array(x_train_envs, dtype=np.float32)
        x_train_envs = 1/x_train_envs
        x_train_layers = [r['layers'] for r in results['train'].values()]
        x_train_layers = np.array(x_train_layers, dtype=np.float32).reshape(-1, 1)
        x_train_parameters = [r['parameters'] for r in results['train'].values()]
        x_train_parameters = np.array(x_train_parameters, dtype=np.float32).reshape(-1, 1)
        x_train_ghn2 = get_embeddings(x_train_archs)
        x_train_p = np.hstack([x_train_parameters, x_train_envs]) #######
        x_train_l = np.hstack([x_train_layers, x_train_envs])  #######
        x_train_g = np.hstack([x_train_ghn2, x_train_envs])  #######
        x_train_gl = np.hstack([x_train_ghn2, x_train_layers, x_train_envs])  #######
        x_train_gp = np.hstack([x_train_ghn2, x_train_parameters, x_train_envs])  #######
        x_train_glp = np.hstack([x_train_ghn2, x_train_layers, x_train_parameters, x_train_envs])  #######
        x_trains = [x_train_p, x_train_l, x_train_g, x_train_gl, x_train_gp, x_train_glp]

        # x_test = extract_graph_embeddings(DeepNets1M.loader(split='test', virtual_edges=virtual_edges, large_images=is_imagenet))
        x_test_archs = [r['model'] for r in results['test'].values()]
        x_test_envs = [[r["nodes"], r["mflop_per_node"], r["gbram_per_node"]] \
                        for r in results['test'].values()]
        x_test_envs = np.array(x_test_envs, dtype=np.float32)
        x_test_envs = 1/x_test_envs
        x_test_layers = [r['layers'] for r in results['test'].values()]
        x_test_layers = np.array(x_test_layers, dtype=np.float32).reshape(-1, 1)
        x_test_parameters = [r['parameters'] for r in results['test'].values()]
        x_test_parameters = np.array(x_test_parameters, dtype=np.float32).reshape(-1, 1)
        x_test_ghn2 = get_embeddings(x_test_archs)
        x_test_p = np.hstack([x_test_parameters, x_test_envs]) #######
        x_test_l = np.hstack([x_test_layers, x_test_envs])  #######
        x_test_g = np.hstack([x_test_ghn2, x_test_envs])  #######
        x_test_gl = np.hstack([x_test_ghn2, x_test_layers, x_test_envs])  #######
        x_test_gp = np.hstack([x_test_ghn2, x_test_parameters, x_test_envs])  #######
        x_test_glp = np.hstack([x_test_ghn2, x_test_layers, x_test_parameters, x_test_envs])  #######
        x_tests = [x_test_p, x_test_l, x_test_g, x_test_gl, x_test_gp, x_test_glp]

        x_names = ['p-','l-','g-','gl-','gp-','glp-']
        # x_search = extract_graph_embeddings(DeepNets1M.loader(split='search', virtual_edges=virtual_edges, large_images=is_imagenet))
        # np.save(ckpt.replace('.pt', '_embed.npy'), np.concatenate((x_train, x_test, x_search)))

    grid_search_params = {
        'kernel': ['rbf'],
        'C': [1, 10, 50, 10 ** 2, 2 * 10 ** 2, 5 * 10 ** 2, 10 ** 3],
        'gamma': ['auto', 0.05, 0.1, 0.2, 0.5],
        'epsilon': [0.05, 0.1, 0.2]
    }

    # for prop, splits in properties.items():
    for i, (x_train,x_test) in enumerate(zip(x_trains, x_tests)):
        prop = "time"
        # y_train, y_test = splits['val'], splits['test']
        y_train = [r for r in properties['time']['train']]
        y_test = [r for r in properties['time']['test']]
        y_train = np.array(y_train)
        y_test = np.array(y_test)

        models = []
        model_names = ['svr', 'lr', 'svr-default', 'poly2', 'mlp5']

        # seeds = [0, 1, 2, 3, None]
        seeds = [0]
        for seed in seeds:
            if seed is not None:
                np.random.seed(seed)
                ind_rand = np.random.permutation(n_train)
            else:
                ind_rand = np.arange(n_train)

        # Find the best hyperparameters of SVR on the training set using cross-validation
        clf = GridSearchCV(SVR(), grid_search_params, cv=5, n_jobs=4)
        clf.fit(x_train[ind_rand], y_train[ind_rand])
        models.append(SVR(**clf.best_params_).fit(x_train, y_train))
        models.append(LinearRegression().fit(x_train, y_train))
        models.append(SVR().fit(x_train, y_train))
        models.append(Pipeline([('poly', PolynomialFeatures(degree=2)), ('linear', LinearRegression(fit_intercept=False))]))
        models.append(MLPRegressor(hidden_layer_sizes=(5,)))
        prefix = "unseen-"+unseen_arch if unseen_arch != None else x_names[i]

        for i, model in enumerate(models):
            model = model.fit(x_train, y_train)
            # print(model.named_steps['linear'].coef_)
            # y_pred = model.predict(x_test)
            y_pred = []
            times = []
            for j,(x,y) in enumerate(zip(x_test, y_test)):
                tic = time()
                pred = model.predict(x.reshape(1, -1))
                y_pred.append(pred)
                times.append(time()-tic)
                results['test'][ids[j]][prefix+model_names[i]] = f'{pred[0]:.2f}'
            y_pred = np.array(y_pred).flatten()
            print(f'{prefix+model_names[i]} prediction time, mean: {np.mean(times):.2f}s, std: {np.std(times):.2f}s')

            # score = kendalltau(y_test, y_pred)[0]  # rank correlation between prediction and test
            # score = mean_squared_error(y_test, y_pred)
            sk_mae = mean_absolute_error(y_test, y_pred)
            ae = np.abs(np.array(y_test) - np.array(y_pred))
            mae = np.mean(ae)
            mstd = np.std(ae)

            print(f'{prefix+model_names[i]}: mae={sk_mae:.3f}/{mae:.3f}, mstd={mstd:.3f}, n_test_samples={len(y_test)}')

            ##########################################################
            #uncomment to print the result for each sample
            ##########################################################
            for i in range(0,x_test.shape[0]):
                print(f'{x_test_archs[i]} {1/x_test_envs[i][0]:.0f} node(s), actual={y_test[i]}s, pred={y_pred[i]:.2f}s')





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

    # save predictions to the file
    original_results['test'] = results['test']
    with open('./predictml/results_%s.json' % dataset, "w") as outfile:
        json.dump(original_results, outfile)

    print('\ndone')

if __name__ == '__main__':
    main()
