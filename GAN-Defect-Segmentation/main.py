import os
import hydra
import torch
from omegaconf import DictConfig
from torchvision.datasets import ImageFolder
from torchvision.transforms import transforms
from tqdm import trange
from src.utils import seed_torch, get_logger

log = get_logger(__name__)


@hydra.main(version_base=None, config_path="configs", config_name="experiment.yaml")
def main(config_global: DictConfig):
    """

    """
    log.info(f"description: {config_global.description}")
    # 初始化个性环境
    config = config_global.my_envs


    # 在pytorch，numpy和python中设置随机数生成器的种子
    seed_torch(config.train.get("seed"))
    log.info(f"seed is : <{config.train.get('seed')}>")

    # 必要时将相对ckpt路径转换为绝对路径
    config.train.resume_from_checkpoint = os.path.join(
        hydra.utils.get_original_cwd(), config.train.get("resume_from_checkpoint")
    )
    log.info(f"pretrained model path: <{config.train.resume_from_checkpoint}>")

    # 初始化数据加载器
    log.info(f"Initialize the DataModule: <{config.datamodule._target_}>\t path: <{config.datamodule.data_dir}>")
    transform=transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), #将图片转换为Tensor,归一化至[0,1]
        transforms.Normalize(mean=[.5,.5,.5],std=[.5,.5,.5])
    ])

    data_dir = hydra.utils.to_absolute_path(config.datamodule.data_dir)
    if config.datamodule.data_dir == "datasets" and not os.path.exists(data_dir):
        from archive_preview import ImagePairs
        dataset = ImagePairs(transform)
    else:
        dataset = ImageFolder(data_dir, transform=transform)
    train_dataloader=torch.utils.data.DataLoader(dataset, batch_size=config.datamodule.batch_size, shuffle=True)

    # 初始化模型加载器
    log.info(f"Initialize the Trainer <{config.model._target_}>")
    train = hydra.utils.instantiate(config.model)

    # 训练模型
    if config_global.get("train"):
        log.info("start training!")
        train.init_weights(pretrained=config.train.resume_from_checkpoint)
        epochs = config.train.epochs
        check_train_loss = 1e4
        with trange(epochs,colour="red") as t:
            for epoch in t:
                t.set_description(f"总进度 Epoch {epoch}/{epochs} :")
                train_acc, train_loss = train.training(train_dataloader)
                t.set_postfix(train_loss=format(train_loss, '.3f'), train_acc=format(train_acc, '.3f'),
                              val_loss=format(train_loss, '.3f'))
                log.info(f"Epoch {epoch}/{epochs} : train_loss={train_loss} train_acc={train_acc} ")
                # 保存模型
                if train_loss < check_train_loss:
                    train.save_model(save_path=config.train.get("resume_from_checkpoint"), new_loss=train_loss)
                    check_train_loss = train_loss




    # 确保一切正常关闭
    log.info("Finalizing!")


if __name__ == "__main__":
    main()
