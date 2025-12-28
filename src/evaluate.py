import torch
from transformers import AutoModelForSequenceClassification

import config
from dataset import get_dataloader
from predict import predict_batch

def evaluate(model, test_dataloader, device):
    total_count = 0
    correct_count = 0
    for inputs in test_dataloader:
        labels = inputs.pop('labels')
        inputs = {k: v.to(device) for k, v in inputs.items()}

        batch_result = predict_batch(model, inputs)
        # batch_result.shape: [batch_size] e.g. [1, 1, 0, 1]

        for target, result in zip(batch_result, labels):
            total_count += 1
            if result == target:
                correct_count += 1
    return correct_count / total_count

def run_evaluate():
    # 准备资源
    # 1.确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 模型
    model = AutoModelForSequenceClassification(config.MODELS_DIR).to(device)
    print("模型加载成功")

    # 3. 数据集
    test_dataloader = get_dataloader(train=False)

    # 4.评估逻辑
    acc = evaluate(model, test_dataloader, device)
    print("评估结果")
    print(f"acc: {acc}")

if __name__ == "__main__":
    run_evaluate()