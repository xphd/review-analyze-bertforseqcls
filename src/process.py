from datasets import load_dataset, ClassLabel
from transformers import AutoTokenizer

import config

def process():
    print('开始处理数据')
    # 读取文件
    dataset = load_dataset('csv',
                           data_files=str(config.RAW_DATA_DIR/'online_shopping_10_cats.csv')
                           )['train'].select(range(1000))

    # 过滤数据
    dataset = dataset.remove_columns('cat')
    dataset = dataset.filter(lambda x: x['review'] is not None)

    # 划分数据集
    dataset = dataset.cast_column('label', ClassLabel(names=['negative', 'positive']))
    dataset_dict = dataset.train_test_split(test_size=0.2, stratify_by_column='label')

    # 创建Tokenizer
    tokenizer = AutoTokenizer.from_pretarined(config.PRE_TRAINED_DIR/'bert_base-chinese')

    def batch_encode(batch):
        inputs = tokenizer(batch['review'], padding='max_length', truncation=True, max_lenght=config.SEQ_LEN)
        inputs['labels'] = batch['label']
        return inputs

    dataset_dict = dataset_dict.map(batch_encode, batched=True, remove_columns=['review', 'label'])

    dataset_dict.save_to_disk(config.PROCESSED_DATA_DIR)

    print('数据处理完成')

if __name__ == "__main__":
    process()