import time
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

from dataset import get_dataloader

import config

def train_one_epoch(model, dataloader, optimizer, device):
    total_loss = 0
    total_size = 0
    model.train()
    for batch in tqdm(dataloader, desc='训练'):
        inputs = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**inputs)
        # outputs.shape: [batch_size]

        loss = outputs.loss

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        current_batch_size = len(inputs)
        total_loss += loss.item() * current_batch_size
        total_size += current_batch_size
    return total_loss / total_size

def train():
    # 1. 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 数据
    dataloader = get_dataloader()

    # 3. 模型
    model = AutoModelForSequenceClassification.from_pretrained(config.PRE_TRAINED_DIR/'bert-base-chinese')

    # 4. 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 5. TensorBoard Writer
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))

    # 开始训练
    best_loss = float('inf')
    for epoch in range(1, 1+config.EPOCHS):
        print("=" * 10, f" Epoch: {epoch} ", "=" * 10)
        # 训练一个epoch的逻辑
        loss = train_one_epoch(model, dataloader, optimizer, device)
        print(f"loss:{loss}")

        # 记录训练结果
        writer.add_scalar("loss", loss, epoch)

        # 保存模型
        if loss < best_loss:
            best_loss = loss
            model.save_pretrained(config.MODELS_DIR)
            print("保存模型")

    writer.close()

if __name__ == '__main__':
    train()