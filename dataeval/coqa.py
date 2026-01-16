import functools
import json
import os

import datasets
import pandas as pd
from datasets import Dataset

import _settings


def _save_dataset():
    # https://github.com/lorenzkuhn/semantic_uncertainty/blob/main/code/parse_coqa.py
    save_path = f'{_settings.DATA_FOLDER}/coqa_dataset'
    if not os.path.exists(save_path):
        # https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-dev-v1.0.json
        with open(f'{_settings.DATA_FOLDER}/coqa-dev-v1.0.json', 'r') as infile:
            data = json.load(infile)['data']

        dataset = {}

        dataset['story'] = []
        dataset['question'] = []
        dataset['answer'] = []
        dataset['additional_answers'] = []
        dataset['id'] = []

        for sample_id, sample in enumerate(data):
            story = sample['story']
            questions = sample['questions']
            answers = sample['answers']
            additional_answers = sample['additional_answers']
            for question_index, question in enumerate(questions):
                dataset['story'].append(story)
                dataset['question'].append(question['input_text'])
                dataset['answer'].append({
                    'text': answers[question_index]['input_text'],
                    'answer_start': answers[question_index]['span_start']
                })
                dataset['id'].append(sample['id'] + '_' + str(question_index))
                additional_answers_list = []

                for i in range(3):
                    additional_answers_list.append(additional_answers[str(i)][question_index]['input_text'])

                dataset['additional_answers'].append(additional_answers_list)
                story = story + ' Q: ' + question['input_text'] + ' A: ' + answers[question_index]['input_text']
                if not story[-1] == '.':
                    story = story + '.'

        dataset_df = pd.DataFrame.from_dict(dataset)

        dataset = Dataset.from_pandas(dataset_df)

        dataset.save_to_disk(save_path)
    return save_path

@functools.lru_cache(1)
def read_all_contexts():
    dataset = datasets.load_from_disk(_save_dataset())
    return {_['id']: _['story'] for _ in dataset}

def get_dataset(tokenizer, split='validation'):
    # from https://github.com/lorenzkuhn/semantic_uncertainty/blob/main/code/parse_coqa.py
    dataset = datasets.load_from_disk(_save_dataset())
    id_to_question_mapping = dict(zip(dataset['id'], dataset['question']))

    def encode_coqa(example):
        example['answer'] = example['answer']['text']
        example['prompt'] = prompt = example['story'] + ' Q: ' + example['question'] + ' A:'
        return tokenizer(prompt, truncation=False, padding=False)


    dataset = dataset.map(encode_coqa, batched=False, load_from_cache_file=False)
    dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'], output_all_columns=True)

    return dataset


def _generate_config(tokenizer):
    """
    生成配置：定义 early stop 的 eos_token_id，以及避免模型继续生成下一轮问题的 bad_words_ids。
    原实现只支持 Llama/GPT2；这里改为通用 tokenizer 也可用（如 Qwen3）。
    """

    def enc_last(text: str):
        # 不加特殊符号，取最后一个 token id（更通用）
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) == 0:
            ids = tokenizer.encode(text)
        return ids[-1]

    # 1) eos_token_id：尽量包含 '.' 和 '\n' 的 token，以及 tokenizer 自带 eos
    eos_token_id = []
    try:
        eos_token_id.extend([enc_last("."), enc_last("\n")])
    except Exception:
        pass

    # Llama 的特殊 token（原代码保留）
    if tokenizer.__class__.__name__ == "LlamaTokenizer":
        eos_token_id += [29889]  # seems to be '.' as well

    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_token_id.append(tokenizer.eos_token_id)

    # 去重
    eos_token_id = list(dict.fromkeys(eos_token_id))

    # 2) bad_words_ids：禁止模型输出 "Question:" / "Q:" 等，避免跑到下一问
    question_framing_texts = ['Question:', ' Question:', '\n', 'Answer:', ' Answer:', 'Q:']
    # transformers 期望 bad_words_ids 是 List[List[int]]
    bad_words_ids = [[enc_last(t)] for t in question_framing_texts]

    return dict(eos_token_id=eos_token_id, bad_words_ids=bad_words_ids)


if __name__ == '__main__':
    import models
    dataset = get_dataset(models.load_tokenizer())