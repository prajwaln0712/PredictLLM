import os
import json
import time
import sys
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse
from torchvision import datasets, transforms
# from time import time
import os
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.multiprocessing as mp
from datetime import timedelta
import logging

#possible improvement: add args for momentum, lr, batch_size, dataset?
PYTORCH_DIR = './'
log_interval = 100  # multiple of the batch size (e.g. will print an update every batch_size * log_interval)
batch_size = 100
momentum = 0.25
learning_rate = 0.00001
cuda = None
results_file = 'results_cifar10.json'


def preprocess_cifar(image_size: 32, world_size, rank):

    # transform original images to image_size^2 size
    if image_size == 32:
        transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.49139968, 0.48215827, 0.44653124), (0.24703233, 0.24348505, 0.26158768))])
    else:
        transform = transforms.Compose(
            [transforms.Resize(image_size),
             transforms.ToTensor(),
             transforms.Normalize((0.49139968, 0.48215827, 0.44653124), (0.24703233, 0.24348505, 0.26158768))])

    # download the dataset if needed
    if not os.path.exists("./cifar_data"):
        trainset = torchvision.datasets.CIFAR10(root='./cifar_data', train=True,
                                                download=True, transform=transform)
        testset = torchvision.datasets.CIFAR10(root='./cifar_data', train=False,
                                               download=True, transform=transform)
    else:
        trainset = torchvision.datasets.CIFAR10(root='./cifar_data', train=True,
                                                download=False, transform=transform)
        testset = torchvision.datasets.CIFAR10(root='./cifar_data', train=False,
                                               download=False, transform=transform)

    # the test set will be fed to a simple data loader
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                             shuffle=False)

    # for the train set, we create a sampler for each worker with a non-overlapping split of the whole dataset
    # we then pass the worker specific sampler to the trainloader
    sampler = DistributedSampler(trainset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
    trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=batch_size, shuffle=False, sampler=sampler, pin_memory=False, num_workers=0)

    return trainloader, testloader


# this is currently not sampling correctly for each worker, please do not use it
def preprocess_mnist(image_size: 32):
    if image_size == 32:
        transform = transforms.Compose(
            [transforms.Lambda(lambda image: image.convert('RGB')),
             transforms.ToTensor(),
             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    else:
        transform = transform = transforms.Compose(
            [transforms.Lambda(lambda image: image.convert('RGB')),
             transforms.Resize(image_size),
             transforms.ToTensor(),
             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    train_dataset = datasets.MNIST(
        'data',
        train=True,
        download=True,
        # transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]))
        transform=transform)
    test_dataset = datasets.MNIST(
        'data',
        train=False,
        download=True,
        transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    return train_loader, test_loader


def save_checkpoint(log_dir, model, optimizer, epoch):
  filepath = log_dir + '/checkpoint-{epoch}.pth.tar'.format(epoch=epoch)
  state = {
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
  }
  torch.save(state, filepath)


def load_checkpoint(log_dir, epoch=1):
  filepath = log_dir + '/checkpoint-{epoch}.pth.tar'.format(epoch=epoch)
  return torch.load(filepath)


# def displayTrainingInput(trainloader, classes):
#     import matplotlib.pyplot as plt
#     import numpy as np
#
#     # functions to show an image
#     def imshow(img):
#         img = img / 2 + 0.5  # unnormalize
#         npimg = img.numpy()
#         plt.imshow(np.transpose(npimg, (1, 2, 0)))
#         plt.show()
#
#     # get some random training images
#     dataiter = iter(trainloader)
#     images, labels = dataiter.next()
#
#     # show images
#     imshow(torchvision.utils.make_grid(images))


# def eval(net, testloader):
#     correct = 0
#     total = 0
#     # since we're not training, we don't need to calculate the gradients for our outputs
#     with torch.no_grad():
#         for data in testloader:
#             images, labels = data
#             # if cuda:
#             #     images = images.cuda()
#             #     labels = labels.cuda()
#
#             # calculate outputs by running images through the network
#             outputs = net(images)
#             # the class with the highest energy is what we choose as prediction
#             _, predicted = torch.max(outputs.data, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()
#
#     print(f'Accuracy of the network on {total} test images: {100 * correct // total} %')


# def displayTestingInput(testloader, classes):
#     from matplotlib.pyplot import imshow
#
#     dataiter = iter(testloader)
#     images, labels = dataiter.next()
#
#     # print images
#     imshow(torchvision.utils.make_grid(images))
#     print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))


def launchTraining(modelName, trainloader, PATH, num_epochs, testloader, rank, world_size, single_node_log_dir, learning_rate, ip, port, verbose=False):
    if os.path.exists(PATH):
        checkpoint = torch.load(PATH)

        model = getattr(torchvision.models, modelName)(pretrained=True) #pretrained matters after you load checkpoint? I dont think so
        # if (cuda):
        #     model = model.cuda()
        model.load_state_dict(checkpoint["model_state_dict"])
        # startEpoch = checkpoint["epoch"]
        # endEpoch = startEpoch + num_epochs
        # epochs = startEpoch, endEpoch
    else:
        model = getattr(torchvision.models, modelName)(pretrained=True)
        # if (cuda):
        #     model = model.cuda()
        # startEpoch = 0
        # endEpoch = startEpoch + num_epochs
        # epochs = startEpoch, endEpoch

    # # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = 'cpu'

    dist.init_process_group("gloo")
    # ddp_model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
    ddp_model = DDP(model)
    # model.eval()
    # criterion = nn.CrossEntropyLoss()
    # optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)

    if rank == 0:
        # print("Training Started")
        toc = time.time()

    for epoch in range(1, num_epochs + 1):

        running_loss, total, correct = 0.0, 1.0, 0.0

        model.train()

        for batch_idx, (data, target) in enumerate(trainloader):
            # data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.cross_entropy(output, target)

            loss.backward()
            optimizer.step()

            # per-batch training accuracy calculation
            running_loss += loss.item()
            _, predicted = torch.max(output, dim=1)
            total += target.size(0)
            correct += torch.sum(predicted == target).item()
            accuracy = 100. * correct / total
            if batch_idx % log_interval == 0 and verbose:
                print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tAccuracy: {:.2f}%'.format(
                    epoch, batch_idx * len(data), len(trainloader) * len(data),
                           100. * batch_idx / len(trainloader), loss.item(), accuracy))

        # saves a checkpoint in the rank 0 node
        # if rank == 0:
        #     save_checkpoint(single_node_log_dir, model, optimizer, num_epochs)

    # loads json results file and adds current result to it
    if rank == 0:
        tic = time.time()
        print(f'\n\nElapsed training time: {(tic - toc):.2f}s\n\n')
        elapsed = tic - toc
        try:
            with open("./"+results_file, "r") as f:
                results = json.load(f)
        except:
            results = {}
        id = "0"
        # print(results)
        if 'tailorml_val' not in results:
            results['tailorml_val'] = {}
            print(f"no previous results, will store experiment in id {id}")
        else:
            # print(results['tailorml_val'].keys())
            for current_id in results['tailorml_val'].keys():
                id = current_id if int(current_id)>int(id) else id
            print(f"largest previous id = {id}, will store experiment in id {int(id)+1}")
            id = int(id) + 1
        id = str(id)

        results['tailorml_val'][id] = {}
        results['tailorml_val'][id]["model"] = modelName
        results['tailorml_val'][id]["nodes"] = world_size
        results['tailorml_val'][id]["mflop_per_node"] = 20764
        results['tailorml_val'][id]["gbram_per_node"] = 256
        results['tailorml_val'][id]["time"] = float(f'{(tic - toc):.2f}')

        with open(results_file, "w") as outfile:
            json.dump(results, outfile)







    # evaluates the current model in the testing set
    # not working
    # if rank == 0:
    #     eval(model, testloader)
    #     displayTestingInput(testloader, classes)

    try:
        dist.destroy_process_group()
    except:
        None


def launchTrainings(allModels, trainloader, PATHS, epochs, testloader):
    for PATH, modelName in zip(PATHS, allModels):
        launchTraining(modelName, trainloader, PATH, epochs, testloader)


def create_log_dir():
    log_dir = os.path.join(PYTORCH_DIR, str(time.time()), 'log')
    os.makedirs(log_dir)
    return log_dir


def main():
    # cuda = torch.device('cuda')

    # creates experiment log directory
    # single_node_log_dir = create_log_dir()
    single_node_log_dir = "./"
    # print("Log directory:", single_node_log_dir)
    # if not os.path.exists('./checkpoints'):
    #     os.makedirs("./checkpoints")

    all_models = ["resnet18", "alexnet", "vgg16", "squeezenet1_0", "densenet161", "googlenet", "shufflenet_v2_x1_0", "mobilenet_v2", \
                "mobilenet_v3_large", "mobilenet_v3_small", "resnext50_32x4d", "wide_resnet50_2", "mnasnet1_0", "efficientnet_b0", \
                "efficientnet_b1", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4", "efficientnet_b5", "efficientnet_b6", \
                "efficientnet_b7", "regnet_y_400mf", "regnet_y_800mf", "regnet_y_1_6gf", "regnet_y_3_2gf", "regnet_y_8gf", \
                "regnet_y_16gf", "regnet_y_32gf", "regnet_y_128gf", "regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf", \
                "regnet_x_3_2gf", "regnet_x_8gf", "regnet_x_16gf", "regnet_x_32gf", "vit_b_16", "vit_b_32", "vit_l_16", \
                "vit_l_32", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]

    # parses arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="model name", default="squeezenet1_0", required=False, choices=all_models)
    parser.add_argument("--epochs", type=int, help="number of epochs", default=1, required=False)
    parser.add_argument("--length", type=int, help="image length (image size = length^2)", default=32, required=False)
    parser.add_argument("--rank", type=int, help="process rank", default=0, required=False)
    parser.add_argument("--size", type=int, help="world size", default=2, required=False)
    parser.add_argument("--ip", type=str, help="master ip", default="10.188.75.1", required=False)
    parser.add_argument("--port", type=int, help="master port", default=29500, required=False)
    parser.add_argument("--iface", type=str, help="network device name", default="ens3", required=False)
    args = parser.parse_args()
    rank = args.rank
    os.environ["RANK"] = str(rank)
    # print(f'rank={rank}')
    world_size = args.size
    os.environ["WORLD_SIZE"] = str(world_size)
    ip = args.ip
    os.environ["MASTER_ADDR"] = str(ip)
    port = args.port
    os.environ["MASTER_PORT"] = str(port)
    iface = args.iface
    os.environ["GLOO_SOCKET_IFNAME"] = str(iface)
    model = args.model
    epochs = args.epochs
    length = args.length

    trainloader, testloader = preprocess_cifar(length, world_size, rank)
    # trainloader, testloader = preprocess_mnist(length)

    if model == "all":
        #TODO review this piece to match else block
        # if rank == 0:
        #     print(f'all models will be trained for {epochs} epochs with image size {length}')
        PATHS = ["./checkpoints/" + model + "_cifar_checkpoint.pth" for model in all_models]
        launchTrainings(all_models, trainloader, PATHS, epochs, testloader)
    else:
        # if rank ==0:
            # print(f'{model} will be trained for {epochs} epochs with image size {length} on {world_size} nodes')
        PATH = "./checkpoints/" + model + "_cifar_checkpoint.pth"
        launchTraining(model, trainloader, PATH, epochs, testloader, rank, world_size, single_node_log_dir, learning_rate, ip, port)

if __name__ == '__main__':
    main()
