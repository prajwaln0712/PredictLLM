import os
import time
import sys
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms

cuda = torch.device('cuda') if torch.cuda else None

def preprocess(image_size: 32):
    if image_size == 32:
        transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    else:
        transform = transform = transforms.Compose(
            [transforms.Resize(image_size),
             transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    transform = transform

    batch_size = 4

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

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                              shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                             shuffle=False, num_workers=2)

    return trainloader, testloader


def displayTrainingInput(trainloader, classes):
    import matplotlib.pyplot as plt
    import numpy as np

    # functions to show an image

    def imshow(img):
        img = img / 2 + 0.5  # unnormalize
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    # get some random training images
    dataiter = iter(trainloader)
    images, labels = dataiter.next()

    # show images
    imshow(torchvision.utils.make_grid(images))


def train(modelName, net, criterion, optimizer, trainloader, epochs):
    for epoch in range(epochs[0], epochs[1]):  # loop over the dataset multiple times

        running_loss, total, correct = 0.0, 1.0, 0.0
        for i, data in enumerate(trainloader, 0):
            oldAccuracy = 100. * correct / total

            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data
            if cuda:
                inputs = inputs.cuda()
                labels = labels.cuda()

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            accuracy = 100. * correct / total
            if i % 2000 == 1999:  # print every 2000 mini-batches
                print(
                    f'[{epoch + 1}, {i + 1:5d}] - '
                    f'loss: {running_loss / 2000:.3f} - '
                    f'accuracy: {accuracy:.3f}%')
                running_loss = 0.0

        PATH = './checkpoints/' + modelName + '_cifar_checkpoint.pth'
        torch.save({
            "epoch": epoch,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": running_loss,
            "accuracy:": 100. * correct / total
        }, PATH)
        print('Model Saved')
    print('Finished Training')
    return net


def eval(net, testloader):
    correct = 0
    total = 0
    # since we're not training, we don't need to calculate the gradients for our outputs
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            if cuda:
                images = images.cuda()
                labels = labels.cuda()

            # calculate outputs by running images through the network
            outputs = net(images)
            # the class with the highest energy is what we choose as prediction
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Accuracy of the network on the 10 test images: {100 * correct // total} %')


def displayTestingInput(testloader, classes):
    from matplotlib.pyplot import imshow
    
    dataiter = iter(testloader)
    images, labels = dataiter.next()

    # print images
    imshow(torchvision.utils.make_grid(images))
    print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))


def launchTraining(modelName, trainloader, PATH, epochs, testloader):
    if os.path.exists(PATH):
        checkpoint = torch.load(PATH)

        # model = torchvision.models.modelName(pretrained=True)
        model = getattr(torchvision.models, modelName)(pretrained=True)
        if (cuda):
            model = model.cuda()
        model.load_state_dict(checkpoint["model_state_dict"])
        startEpoch = checkpoint["epoch"]
        endEpoch = startEpoch + epochs
        epochs = startEpoch, endEpoch
    else:
        model = getattr(torchvision.models, modelName)(pretrained=False)
        if (cuda):
            model = model.cuda()
        startEpoch = 0
        endEpoch = startEpoch + epochs
        epochs = startEpoch, endEpoch

    model.eval()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    print("Training Started")
    toc = time.time()
    net = train(modelName, model, criterion, optimizer, trainloader, epochs)
    tic = time.time()
    print(tic - toc)

    eval(net, testloader)

    # displayTestingInput(testloader, classes)


def launchTrainings(allModels, trainloader, PATHS, epochs, testloader):
    for PATH, modelName in zip(PATHS, allModels):
        launchTraining(modelName, trainloader, PATH, epochs, testloader)


def main():
    # print(torch.cuda.device_count())
    # print(torch.cuda.current_device())
    # cuda = torch.device('cuda')

    if not os.path.exists('./checkpoints'):
        os.makedirs("./checkpoints")
    classes = ('plane', 'car', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    if len(sys.argv) == 2:
        trainloader, testloader = preprocess()

        print("The training will go on for all trainings in the pytorch hub models. Models that will be trained are: ")
        allModels = "resnet18", "alexnet", "vgg16", "squeezenet1_0", "densenet161", "googlenet", "shufflenet_v2_x1_0", "mobilenet_v2", \
                    "mobilenet_v3_large", "mobilenet_v3_small", "resnext50_32x4d", "wide_resnet50_2", "mnasnet1_0", "efficientnet_b0", \
                    "efficientnet_b1", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4", "efficientnet_b5", "efficientnet_b6", \
                    "efficientnet_b7", "regnet_y_400mf", "regnet_y_800mf", "regnet_y_1_6gf", "regnet_y_3_2gf", "regnet_y_8gf", \
                    "regnet_y_16gf", "regnet_y_32gf", "regnet_y_128gf", "regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf", \
                    "regnet_x_3_2gf", "regnet_x_8gf", "regnet_x_16gf", "regnet_x_32gf", "vit_b_16", "vit_b_32", "vit_l_16", \
                    "vit_l_32", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"

        epochs = int(sys.argv[1])
        print(allModels, '\n', epochs)

        PATHS = ["./checkpoints/" + model + "_cifar_checkpoint.pth" for model in allModels]

        launchTrainings(allModels, trainloader, PATHS, epochs, testloader)
    else:
        modelName = sys.argv[1]
        epochs = int(sys.argv[2])
        image_size = int(sys.argv[3])

        trainloader, testloader = preprocess(image_size)

        PATH = "./checkpoints/" + modelName + "_cifar_checkpoint.pth"

        print(f'{modelName} will be trained for {epochs} epochs with image size {image_size}')
        launchTraining(modelName, trainloader, PATH, epochs, testloader)

    # displayTrainingInput(trainloader, classes)


if __name__ == '__main__':
    main()
