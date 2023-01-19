import json
import tqdm
from ppuda.utils import capacity, adjust_net, infer
from ppuda.ghn.nn import GHN2
import torchvision
import torch

dataset = "cifar10"
# dataset = "imagenet"
# dataset = "cifar10_gpu"
# gpu = ''
gpu = '_gpu'
num_classes = 10
ghn = GHN2(dataset)
results_file = f'results_{dataset}{gpu}.json'
results = {}

def get_children(model: torch.nn.Module):
    children = list(model.children())
    flatt_children = []
    if children == []:
        return model
    else:
       for child in children:
            try:
                flatt_children.extend(get_children(child))
            except TypeError:
                flatt_children.append(get_children(child))
    return flatt_children


def main():
    with open("./" +results_file, "r") as f:
        results = json.load(f)

    for k, entry in tqdm.tqdm(results[dataset].items()):
        arch = entry['model']
        kw_args = {'aux_logits': False,
                   'init_weights': False} if arch == 'googlenet' else {}  # ignore auxiliary outputs in googlenet

        model = eval('torchvision.models.%s(num_classes=%d, **kw_args)' % (arch, num_classes))
        # alternatively use the ghn model for calculating statistics
        # model = ghn(adjust_net(eval('torchvision.models.%s(num_classes=%d, **kw_args)' % (arch, num_classes)),
        #                        large_input=False))

        # find out number of parameters
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        entry['parameters'] = params

        # find out number of layers
        layer_list = get_children(model)
        layers = len(layer_list)
        results[dataset][k]['layers'] = layers

    with open(results_file, "w") as outfile:
        json.dump(results, outfile)

    print('done')


if __name__ == "__main__":
    main()
