import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import config

def predict_batch(model, inputs):
    """
    批量预测
    :param model: 模型
    :param inputs: 输入
    :return: 预测结果
    """
    model.eval()
    with torch.no_grad():
        output = model(**inputs)
        logits = output.logits
        # logits.shape: [batch_size, 2]
    result = torch.argmax(logits, dim=-1)
    # result.shape: [batch_size]
    return result.tolist()

def predict(text, model, tokenizer, device):
    # 1.处理输入
    inputs = tokenizer(text, padding='max_length', truncation=True, max_length=config.SEQ_LEN, return_tensor='pt')

    # 2.预测逻辑
    inputs = {k: v.to(device) for k, v in inputs.items()}
    batch_result = predict_batch(model, inputs)

    return batch_result[0]

def run_predict():
    # 准备资源
    # 1.确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRE_TRAINED_DIR/'bert-base-chinese')

    # 3. 模型
    model = AutoModelForSequenceClassification(config.MODELS_DIR).to(device)

    print("模型加载成功")

    print("欢迎情感分析模型(输入q或者quit退出)")

    while True:
        user_input = input("> ")
        if user_input in ['q', 'quit']:
            print('欢迎下次再来')
            break
        if user_input.strip() == '':
            print('请输入内容')
            continue

        result = predict(user_input, model, tokenizer, device)
        if result == 1 :
            print(f"正向")
        else:
            print(f"负向")

if __name__ == "__main__":
    run_predict()