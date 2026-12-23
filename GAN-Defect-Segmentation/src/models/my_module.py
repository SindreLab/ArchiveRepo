import os
import torch
from torch import nn
from tqdm import tqdm

from src.utils import get_logger
from torchmetrics import Accuracy, Dice

log = get_logger(__name__)


class MyTrain:
    """

    """

    def __init__(
            self,
            G_net: torch.nn.Module,  # 网络
            D_net: torch.nn.Module,  # 网络
            loss1: torch.nn.Module,  # 损失torch.nn.CrossEntropyLoss()
            loss2: torch.nn.Module,
            G_optimizer,
            D_optimizer,
            device: str,
            num_classes: int,
    ):
        super().__init__()
        #
        self.device = device
        self.num_classes = num_classes
        # 初始化网络
        self.D = D_net.to(self.device)
        # 初始化网络
        self.G = G_net.to(self.device)
        # 损失函数
        self.loss1 = loss1
        self.loss2 = loss2
        # 优化器
        self.G_optim = G_optimizer(params=self.G.parameters())
        self.D_optim = D_optimizer(params=self.D.parameters())

        # 为了记录到目前为止最好的验证准确性，方便保存最优模型
        self.val_acc_best = 0

    def step(self, batch):
        y = batch[0][:, :, :, 0:256].to(self.device)
        x = batch[0][:, :, :, 256:].to(self.device)

        # train D
        self.D_optim.zero_grad()
        D_result = self.D(x, y).squeeze()
        D_real_loss = self.loss1(D_result, torch.ones(D_result.size()).cuda())

        G_result = self.G(x)
        D_result = self.D(x, G_result).squeeze()
        D_fake_loss = self.loss1(D_result, torch.zeros(D_result.size()).cuda())

        D_train_loss = (D_real_loss + D_fake_loss) * 0.5
        D_train_loss.backward()
        self.D_optim.step()

        # train G
        self.G_optim.zero_grad()

        G_result = self.G(x)
        D_result = self.D(x, G_result).squeeze()

        G_train_loss = self.loss1(D_result, torch.ones(D_result.size()).cuda()) + 0.1 * self.loss2(G_result, y)
        G_train_loss.backward()
        self.G_optim.step()

        return G_train_loss, D_train_loss

    def training(self, dataset_loader):
        self.G.train()
        self.D.train()
        total_loss = 0
        # 进度条
        with tqdm(dataset_loader, desc=f'训练 : ', colour="blue", leave=False) as t:
            for batch in t:
                G_train_loss, D_train_loss = self.step(batch)

                total_loss += G_train_loss.item()
                # 在每个步骤中更新进度条
                t.set_postfix(loss_G=format(G_train_loss, '.3f'), loss_D=format(D_train_loss, '.3f'))

        loss = total_loss / len(dataset_loader)
        log.info(f"G_train_loss:<{loss}")
        return 0, loss

    def save_model(self, save_path, new_loss):
        checkpoint = {
            "net": self.G.state_dict(),
            'optimizer': self.G_optim.state_dict(),
            "loss": new_loss
        }
        log.info(f"Save Model, Path:{save_path}，==>loss:{new_loss}\n")
        torch.save(checkpoint, save_path)

    def init_weights(self, pretrained=''):
        log.info('=> init Conv2d and BatchNorm2d ')
        for m in self.G.modules():
            if isinstance(m, nn.Conv2d):
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.normal_(m.weight, std=0.001)
                # nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        if os.path.isfile(pretrained):
            pre_model = torch.load(pretrained)
            pretrained_dict = pre_model['net']
            self.G_optim.load_state_dict(pre_model['optimizer'])
            log.info('=> load pretrained  {} => loss :{}'.format(pretrained, pre_model["loss"]))
            model_dict = self.G.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                               if k in model_dict.keys()}
            for k, _ in pretrained_dict.items():
                log.info('=> load {} in  {}'.format(k, pretrained))
            model_dict.update(pretrained_dict)
            self.G.load_state_dict(model_dict)
