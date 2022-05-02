import argparse
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from time import time
import os
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.multiprocessing as mp
from datetime import timedelta

 
# Specify training parameters
batch_size = 100
momentum = 0.5
log_interval = 100
PYTORCH_DIR = './'
# rank = 1
# ip = "129.21.175.235"
# ip = "129.21.117.161"
# ip = "10.188.75.1"
# port = "29500"

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x)

def train_one_epoch(model, device, data_loader, optimizer, epoch):
    print('training')

    model.train()
    for batch_idx, (data, target) in enumerate(data_loader):
        # data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(data_loader) * len(data),
                100. * batch_idx / len(data_loader), loss.item()))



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


def create_log_dir():
  log_dir = os.path.join(PYTORCH_DIR, str(time()), 'MNISTDemo')
  os.makedirs(log_dir)
  return log_dir


def train(rank, world_size,  single_node_log_dir, learning_rate, ip, port, num_epochs):
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  # print(f'dist.is_available()={torch.distributed.is_available()}')
  # print(f'dist.is_initialized()={torch.distributed.is_initialized()}')

  # dist.init_process_group("gloo", rank=rank, world_size=world_size, init_method=f'tcp://{ip}:{port}')
  # server_store = dist.TCPStore(ip, port, 2, True, timedelta(seconds=30))
  # dist.init_process_group("gloo", rank=rank, world_size=world_size, store=server_store)
  # dist.init_process_group("gloo", rank=rank, world_size=world_size)
  # dist.init_process_group("gloo", init_method="env://")
  dist.init_process_group("gloo")

  # print(f'dist.is_available()={torch.distributed.is_available()}')
  # print(f'dist.is_initialized()={torch.distributed.is_initialized()}')
  # print(f'rank = {dist.get_rank()}')

  train_dataset = datasets.MNIST(
    'data', 
    train=True,
    download=True,
    transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]))
  data_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  # model = Net().to(device)
  model = Net()
  ddp_model = DDP(model)
  optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
  for epoch in range(1, num_epochs + 1):
    train_one_epoch(ddp_model, device, data_loader, optimizer, epoch)
    save_checkpoint(single_node_log_dir, model, optimizer, epoch)
    

def test(log_dir):
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  loaded_model = Net().to(device)
  checkpoint = load_checkpoint(log_dir)
  loaded_model.load_state_dict(checkpoint['model'])
  loaded_model.eval()

  test_dataset = datasets.MNIST(
    'data', 
    train=False,
    download=True,
    transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]))
  data_loader = torch.utils.data.DataLoader(test_dataset)
  test_loss = 0
  for data, target in data_loader:
      data, target = data.to(device), target.to(device)
      output = loaded_model(data)
      test_loss += F.nll_loss(output, target)
  test_loss /= len(data_loader.dataset)
  print("Average test loss: {}".format(test_loss.item()))


def main():
    single_node_log_dir = create_log_dir()
    print("Log directory:", single_node_log_dir)
    learning_rate = 0.001

    ip = "10.188.75.1"
    port = 29500
    num_epochs = 1



    # os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    # os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"
    # os.environ["TORCH_CPP_LOG_LEVEL"] = "INFO"
    # logging.basicConfig()
    # logging.root.setLevel(logging.NOTSET)
    # logging.getLogger().info('env set')

    # mp.spawn(train,
    #     args=(world_size, single_node_log_dir, learning_rate,),
    #     nprocs=world_size,
    #     join=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--rank",  type=int, help="process rank", default=0, required=False)
    parser.add_argument("--size", type=int, help="world size", default=2, required=False)
    parser.add_argument("--ip", type=str, help="master ip", default="10.188.75.1", required=False)
    parser.add_argument("--port", type=int, help="master port", default=29500, required=False)
    parser.add_argument("--device", type=str, help="network device name", default="mpqemubr0", required=False)

    args = parser.parse_args()
    rank = args.rank
    os.environ["RANK"] = str(rank)
    print(f'rank={rank}')

    world_size = args.size
    os.environ["WORLD_SIZE"] = str(world_size)

    ip = args.ip
    os.environ["MASTER_ADDR"] = str(ip)

    port = args.port
    os.environ["MASTER_PORT"] = str(port)

    device = args.device
    os.environ["GLOO_SOCKET_IFNAME"] = str(device)

    train(rank=rank, world_size=world_size, single_node_log_dir=single_node_log_dir, learning_rate=learning_rate, ip=ip, port=port, num_epochs=num_epochs)


if __name__=="__main__":
    # Environment variables which need to be
    # set when using c10d's default "env"
    # initialization mode.


    tic = time()

    main()

    toc = time()
    print(toc - tic)

