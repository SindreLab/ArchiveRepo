import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO: 将BatchNorm2d换成InstanceNorm2d

class PA(nn.Module):
    """PA is pixel attention"""

    def __init__(self, nf=64):
        super(PA, self).__init__()
        self.conv = nn.Conv2d(nf, nf, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.conv(x)
        y = self.sigmoid(y)
        out = torch.mul(x, y)

        return out


class ResBlock(nn.Module):
    def __init__(self, nf=64):
        super(ResBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.BatchNorm2d(nf),
            nn.ReLU(),
            nn.Conv2d(nf, nf, 3, padding=1),
        )

    def forward(self, x):
        out = self.conv_block(x) + x
        return out


def normal_init(m, mean, std):
    if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
        m.weight.data.normal_(mean, std)
        m.bias.data.zero_()


class generator(nn.Module):
    # initializers
    def __init__(self, d=128):
        super(generator, self).__init__()
        # 编码器
        self.conv1 = nn.Conv2d(3, d, 4, 2, 1)
        self.conv1_bn = nn.BatchNorm2d(d)
        self.conv2 = nn.Conv2d(d, d * 2, 4, 2, 1)
        self.conv2_bn = nn.BatchNorm2d(d * 2)
        self.conv3 = nn.Conv2d(d * 2, d * 4, 4, 2, 1)
        self.conv3_bn = nn.BatchNorm2d(d * 4)
        self.conv4 = nn.Conv2d(d * 4, d * 8, 4, 2, 1)
        self.conv4_bn = nn.BatchNorm2d(d * 8)

        # PA
        self.pa1 = PA(d)
        self.pa2 = PA(d * 2)
        self.pa3 = PA(d * 4)

        # Resblock
        self.ResBlock = nn.Sequential()
        for _ in range(7):
            self.ResBlock.add_module('ResBlock', ResBlock(d * 8))

        # 解码器
        self.deconv1 = nn.ConvTranspose2d(d * 8 * 2, d * 4, 4, 2, 1)
        self.deconv1_bn = nn.BatchNorm2d(d * 4)
        self.deconv2 = nn.ConvTranspose2d(d * 4 * 2, d * 2, 4, 2, 1)
        self.deconv2_bn = nn.BatchNorm2d(d * 2)
        self.deconv3 = nn.ConvTranspose2d(d * 2 * 2, d, 4, 2, 1)
        self.deconv3_bn = nn.BatchNorm2d(d)
        self.deconv4 = nn.ConvTranspose2d(d * 2, 3, 4, 2, 1)


    def forward(self, input):
        e_128 = self.pa1(self.conv1_bn(self.conv1(F.leaky_relu(input, 0.2))))
        e_64 = self.pa2(self.conv2_bn(self.conv2(F.leaky_relu(e_128, 0.2))))
        e_32 = self.pa3(self.conv3_bn(self.conv3(F.leaky_relu(e_64, 0.2))))
        e_16 = self.conv4_bn(self.conv4(F.leaky_relu(e_32, 0.2)))

        res_out = self.ResBlock(e_16)

        d_16 = torch.cat([res_out, e_16], 1)
        d_32 = self.deconv1_bn(self.deconv1(F.relu(d_16)))
        d_32 = torch.cat([d_32, e_32], 1)
        d_64 = self.deconv2_bn(self.deconv2(F.relu(d_32)))
        d_64 = torch.cat([d_64, e_64], 1)
        d_128 = self.deconv3_bn(self.deconv3(F.relu(d_64)))
        d_128 = torch.cat([d_128, e_128], 1)
        feat = self.deconv4(F.relu(d_128))
        out = F.tanh(feat)

        return out

        # weight_init
    def weight_init(self, mean, std):
        for m in self._modules:
            normal_init(self._modules[m], mean, std)


class discriminator(nn.Module):
    # initializers
    def __init__(self, d=64):
        super(discriminator, self).__init__()
        self.conv1 = nn.Conv2d(6, d, 4, 2, 1)
        self.conv2 = nn.Conv2d(d, d * 2, 4, 2, 1)
        self.conv2_bn = nn.BatchNorm2d(d * 2)
        self.conv3 = nn.Conv2d(d * 2, d * 4, 4, 2, 1)
        self.conv3_bn = nn.BatchNorm2d(d * 4)
        self.conv4 = nn.Conv2d(d * 4, d * 8, 4, 1, 1)
        self.conv4_bn = nn.BatchNorm2d(d * 8)
        self.conv5 = nn.Conv2d(d * 8, 1, 4, 1, 1)

    # weight_init
    def weight_init(self, mean, std):
        for m in self._modules:
            normal_init(self._modules[m], mean, std)

    # forward method
    def forward(self, input, label):
        x = torch.cat([input, label], 1)
        x = F.leaky_relu(self.conv1(x), 0.2)
        x = F.leaky_relu(self.conv2_bn(self.conv2(x)), 0.2)
        x = F.leaky_relu(self.conv3_bn(self.conv3(x)), 0.2)
        x = F.leaky_relu(self.conv4_bn(self.conv4(x)), 0.2)
        x = F.sigmoid(self.conv5(x))

        return x


if __name__ == '__main__':
    from torchsummary import summary
    G = generator()
    D = discriminator()
    G.weight_init(mean=0.0, std=0.02)
    D.weight_init(mean=0.0, std=0.02)
    input_data = torch.randn(1, 3, 256, 256)
    print(G(input_data).size())
    summary(G.cuda(), (3, 256, 256))
