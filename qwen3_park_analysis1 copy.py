import os
import torch
from threading import Thread
from transformers.generation.streamers import TextIteratorStreamer
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm
import chardet
import re
import random

# 模型路径
MODEL_PATH = "./model_qwen3"

# 16个属性名称
ATTRIBUTES = [
    "平静安逸性", "自然性", "物种丰富性", "空间性", "眺望性", "庇护性", "社会性","文化性",
    "复杂性", "一致性", "易读性", "神秘性",
    "远离性", "魅力性", "连贯性", "兼容性"
]

# 1. 属性详细定义字典
ATTRIBUTE_DEFINITIONS = {
    "平静安逸性": "安静舒适，无人打扰，宁静、安稳、放松，安详、平静感、和谐、舒适、无喧嚣，沉静、和平氛围、休息感、不被打扰、安逸自在、无干扰",
    "自然性": "动植物自然生长，野生，天然、野性、生态原始、原生态、自然风貌、自由生长、生态和谐、原生环境、非人工化、生态友好",
    "物种丰富性": "丰富的动植物，多样性、生物丰富度、多种多样、生态富集、物种多样性，生物量高、动植物繁多、生态丰度、种类齐全、生物群落丰富",
    "空间性": "连贯的，整体的，自由活动的空间，人能自由活动，连贯空间、整体布局、自由活动性、空间整合",
    "眺望性": "开阔、深远的视野，便于远眺景观，增强视觉享受和空间感，远景、视野广阔、眺望点、观景性，开敞视野、全景感、远眺机会、风景线、视野无遮挡",
    "庇护性": "封闭，私密，安全，提供保护感，使人感到隐蔽和安全，保护性、隐蔽性、安全港湾、庇护所，隔离感",
    "社会性": "人群聚集，交流，娱乐，社会功能和社区感，社交性、聚会点、娱乐设施、集体互动，人群活力、公共活动、社交场所、娱乐空间、互动机会",
    "文化性": "文化，历史，传统建筑、历史故事，增强环境的教育和认同价值，文化价值、历史意义、传统元素、遗产性，文化遗产、教育意义、故事性、文化底蕴、历史氛围",
    "复杂性": "环境具有多样、丰富和多变的元素，鼓励探索、思考和发现，避免单调，复杂，丰富，多样，不同，探索性强，可供思考，多样性、丰富性、多变性、探索感、深度，层次感、变化多端、思考激发、动态丰富、不单一、可供探索",
    "一致性": "秩序感，引导注意力，连贯，有序，重复，统一，元素统一、有序排列，协调性、统一感、有序结构、模式化，一致性、规律性、引导感、重复统一、逻辑布局，和谐感",
    "易读性": "易于理解、记忆和导航，具有独特标志，结构良好，容易在场景中找到方向，可识别，独特有意义，清晰、辨识度、导向性、可理解，标志明显、用户友好",
    "神秘性": "吸引，好奇心驱动，鼓励探索未知或隐藏元素，增加趣味，神秘感、吸引力，激发兴趣",
    "远离性": "提供远离烦恼和日常压力的空间，促进休息和恢复，休息区、放松感、逃避性，恢复空间、远离喧嚣、心理解脱、休息港湾",
    "魅力性": "美，吸引，激发了解、探索、欣赏和花时间停留的欲望，探索价值、迷人度，美学魅力、兴趣点、探索发现、欣赏价值、停留意愿、乐趣",
    "连贯性": "协调，秩序，与周围相适应，形成了一个整体，协调性、整体感、融合、统一性，适应性、和谐整合、连续流动、无缝连接、整体统一",
    "兼容性": "做喜欢的事情，归属感，融为一体，适合，找到快乐，适合活动，提供归属感和快乐，使人感到融入和享受，适应性、舒适度、快乐源、适合性，融入感、活动匹配、归属空间、快乐体验、用户契合、舒适契合",
    "总的情感极性": "评论整体表达的情感倾向，如积极、消极或中性，反映用户对环境的总体评价，即-1 负面，0中性，1正面，评分范围为-1（负面情感）到1（正面情感），0表示中性情感"
}

def detect_encoding(file_path):
    """检测文件编码"""
    with open(file_path, 'rb') as file:
        raw_data = file.read()
        result = chardet.detect(raw_data)
        return result['encoding']

class StopOnTokens(StoppingCriteria):
    def __init__(self, model):
        self.model = model

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        stop_ids = self.model.config.eos_token_id
        # 兼容int和list
        if isinstance(stop_ids, int):
            stop_ids = [stop_ids]
        for stop_id in stop_ids:
            if input_ids[0][-1] == stop_id:
                return True
        return False

def load_model():
    """加载Qwen3模型和分词器"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype="auto",
            device_map="auto"
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer
    except Exception as e:
        print(f"Error loading model: {e}")
        exit(1)

def create_prompt(train_data):
    """创建提示信息"""
    # 获取当前属性名称（假设train_data的第五列是属性列）
    current_attribute = train_data.columns[4] if len(train_data.columns) > 4 else "属性"
    
    # 获取属性定义
    attribute_definition = ATTRIBUTE_DEFINITIONS.get(current_attribute, "")

    prompt = f"""你是一个专业的风景园林学，生态学，环境心理学专家。你的任务是分析评论中提到的{current_attribute}属性，判断该属性的满足程度。
    属性定义：{attribute_definition}
    评分标准：
    -1：非常不满足该属性
    0：未提及该属性或中性
    1：非常满足该属性
    请仔细阅读每条评论，按照以下步骤完成分析：
    1. 首先分析{current_attribute}属性是如何体现在评论中的
    2. 然后根据评分标准给出准确的评分
示例评论及分析结果：
"""
    
    # 按评分分组示例，提高学习效果
    examples_by_score = {-1: [], 0: [], 1: []}
    for idx, row in train_data.iterrows():
        try:
            value = int(row[current_attribute]) if pd.notna(row[current_attribute]) else 0
            if value in examples_by_score:
                examples_by_score[value].append((row['文本'], value))
        except:
            continue
    
    # 添加示例，确保各类别都有代表性样本
    example_count = 0
    for score in [-1, 0, 1]:
        for text, value in examples_by_score[score]:
            if example_count >= 15:  # 限制示例数量
                break
            prompt += f"\n示例 {example_count + 1}：\n"
            prompt += f"评论：{text}\n"
            prompt += "分析理由：\n"
            prompt += f"- {current_attribute}："
            if value == 1:
                prompt += "非常满足，因为评论中提到了非常满足{current_attribute}相关内容。\n"
            elif value == -1:
                prompt += "非常不满足，因为评论中提到了非常不满足{current_attribute}相关内容。\n"
            else:
                prompt += "未明确提及{current_attribute}或中性评价。\n"
            prompt += f"\n最终评分：{value}\n"
            example_count += 1
            if example_count >= 15:
                break
    
    # 明确要求输出格式
    prompt += """
请严格按照以下格式输出：
分析理由：
- {current_attribute}：……
……（最多三条理由）
最终评分：
-1
只输出一行数字作为最终评分。
"""
    return prompt

def parse_model_output(output_text):
    """解析模型输出，提取预测值"""
    try:
        # 查找单独的数字行
        for line in output_text.split('\n'):
            line = line.strip()
            # 检查是否为单个数字
            if line in ['-1', '0', '1']:
                return int(line)
        
        # 如果没找到单独的数字，返回默认值0
        return 0
    except:
        return 0

def extract_final_answer_from_thinking(text):
    # 匹配 </think> 后的内容
    match = re.search(r"</think>(.*)", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()

def predict_single_attribute(model, tokenizer, comment, prompt, stop, attr, print_debug=False, enable_thinking=False):
    attr_def = ATTRIBUTE_DEFINITIONS[attr]
    single_prompt = (
        f"属性定义：{attr}：{attr_def}\n"
        f"评论内容：{comment}\n"
        f"请判断该评论的“{attr}”属性，评分只能是-1、0、1，-1表示非常不满足该属性。1表示非常满足该属性。0表示未提及该属性或中性,也就是说除了非常满足或者非常不满足外都是0。\n"
        f"严格只输出一个数字，不要输出任何解释或其他内容。"
    )
    messages = [{"role": "user", "content": single_prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    if enable_thinking:
        # 非流式，完整输出，max_new_tokens=512
        output = model.generate(
            input_ids=model_inputs.input_ids,
            max_new_tokens=512,
            do_sample=True,
            top_p=0.8,
            temperature=0.7,
            repetition_penalty=1.2,
            stopping_criteria=StoppingCriteriaList([stop]),
            eos_token_id=model.config.eos_token_id,
        )
        generated_text = tokenizer.decode(output[0][model_inputs.input_ids.shape[1]:], skip_special_tokens=True)
    else:
        # 流式
        streamer = TextIteratorStreamer(
            tokenizer, 
            skip_prompt=True, 
            skip_special_tokens=True
        )
        generation_kwargs = {
            "input_ids": model_inputs.input_ids,
            "streamer": streamer,
            "max_new_tokens": 128,
            "do_sample": True,
            "top_p": 0.8,
            "temperature": 0.7,
            "repetition_penalty": 1.2,
            "stopping_criteria": StoppingCriteriaList([stop]),
            "eos_token_id": model.config.eos_token_id,
        }
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()
        generated_text = ""
        for new_text in streamer:
            if new_text:
                generated_text += new_text
    if print_debug:
        print(f"模型原始输出({attr})：", generated_text)
    if enable_thinking:
        generated_text = extract_final_answer_from_thinking(generated_text)
    for v in ['-1', '0', '1']:
        if v in generated_text:
            return int(v)
    return 0

def calculate_metrics(y_true, all_true_values, all_pred_values, y_pred, attribute_name):
    """计算评估指标，支持Micro和Macro F1及其P和R"""
    metrics = {}
    
    # 单属性指标
    true_vals = [row[0] for row in y_true]
    pred_vals = [row[0] for row in y_pred]
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_vals, pred_vals, average='weighted', zero_division='warn'
    )
    metrics[attribute_name] = {
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    }
    
    # 添加到总体指标列表中
    all_true_values.extend(true_vals)
    all_pred_values.extend(pred_vals)
    
    return metrics

def save_results(original_df, predictions, metrics, sheet_name, current_attribute):
    """保存结果到Excel文件"""
    # 复制原始DataFrame
    result_df = original_df.copy()
    
    # 将后15行的当前属性值替换为预测值
    for i, pred_value in enumerate(predictions):
        result_df.iloc[i+16, result_df.columns.get_loc(current_attribute)] = pred_value
    
    # 保存结果
    with pd.ExcelWriter(f"results_{sheet_name}.xlsx") as writer:
        # 保存完整数据（包含预测结果）
        result_df.to_excel(writer, sheet_name='预测结果', index=False)
        
        # 保存评估指标
        metrics_data = {
            'Attribute': [current_attribute, 'Total'],
            'Precision': [metrics['当前属性']['Precision'], metrics['Total']['Precision']],
            'Recall': [metrics['当前属性']['Recall'], metrics['Total']['Recall']],
            'F1': [metrics['当前属性']['F1'], metrics['Total']['F1']]
        }
        metrics_df = pd.DataFrame(metrics_data)
        metrics_df.to_excel(writer, sheet_name='评估指标', index=False)

# main和主流程支持enable_thinking参数

def main(print_debug=False, enable_thinking=False):
    # 初始化模型
    model, tokenizer = load_model()
    stop = StopOnTokens(model)
    
    # 读取Excel文件
    excel_file = 'labeled_sample.xlsx'
    output_file = 'results_labeled_sample.xlsx'
    
    # 获取所有sheet名称
    xl_file = pd.ExcelFile(excel_file)
    sheet_names = xl_file.sheet_names
    
    # 用于存储所有评估指标和预测结果
    all_metrics = {}
    all_true_values = []
    all_pred_values = []
    all_results = {}
    
    # 读取每个sheet
    for sheet_name in sheet_names:
        try:
            print(f"\nProcessing sheet: {sheet_name}")
            df = pd.read_excel(excel_file, sheet_name=sheet_name)
            
            # 获取当前属性名称（第五列）
            current_attribute = df.columns[4] if len(df.columns) > 4 else "属性"
            print(f"Current attribute: {current_attribute}")
            
            # 数据预处理：检查评分数据的完整性
            print(f"Processing {sheet_name} - {current_attribute}")
            
            # 检查训练数据（第2-16行，索引1-15）
            train_data = df.iloc[1:16]
            train_scores = train_data[current_attribute]
            missing_train_scores = train_scores.isna().sum()
            
            if missing_train_scores > 0:
                print(f"ERROR: Training data has {missing_train_scores} missing scores for {current_attribute}")
                print("Missing rows in training data:")
                missing_indices = train_data[train_scores.isna()].index
                for idx in missing_indices:
                    print(f"  Row {idx}: {train_data.loc[idx, '编号']} - {train_data.loc[idx, '文本'][:50]}...")
                raise ValueError(f"Training data for {current_attribute} has missing scores. Cannot proceed.")
            
            # 检查测试数据（第17-31行，索引16-30）
            test_data = df.iloc[16:31]
            test_scores = test_data[current_attribute]
            missing_test_scores = test_scores.isna().sum()
            
            if missing_test_scores > 0:
                print(f"ERROR: Test data has {missing_test_scores} missing scores for {current_attribute}")
                print("Missing rows in test data:")
                missing_indices = test_data[test_scores.isna()].index
                for idx in missing_indices:
                    print(f"  Row {idx}: {test_data.loc[idx, '编号']} - {test_data.loc[idx, '文本'][:50]}...")
                raise ValueError(f"Test data for {current_attribute} has missing scores. Cannot proceed.")
            
            # 验证评分值的有效性
            all_scores = pd.concat([train_scores, test_scores])
            invalid_scores = all_scores[~all_scores.isin([-1, 0, 1])]
            
            if len(invalid_scores) > 0:
                print(f"ERROR: Found invalid scores for {current_attribute}: {invalid_scores.unique()}")
                print("Invalid score rows:")
                for idx in invalid_scores.index:
                    print(f"  Row {idx}: Score={df.loc[idx, current_attribute]} - {df.loc[idx, '文本'][:50]}...")
                raise ValueError(f"Invalid scores found for {current_attribute}. Only -1, 0, 1 are allowed.")
            
            # 确保评分为整数类型
            df[current_attribute] = df[current_attribute].astype(int)
            print(f"✓ {current_attribute}: Training data has {len(train_data)} samples, Test data has {len(test_data)} samples")
            print(f"✓ Score distribution: -1: {(all_scores == -1).sum()}, 0: {(all_scores == 0).sum()}, 1: {(all_scores == 1).sum()}")
            
            # 分割训练集和测试集：前15行作为训练样本，后15行作为测试集
            # 注意：跳过第一行标题行，所以实际是第2-16行作为训练，第17-31行作为测试
            train_data = df.iloc[1:16]  # 第2-16行（索引1-15）
            test_data = df.iloc[16:31]   # 第17-31行（索引16-30）
            
            # 创建提示信息
            prompt = create_prompt(train_data)
            
            # 预测测试集
            print("Predicting test data...")
            y_true = []
            y_pred = []
            for _, row in tqdm(test_data.iterrows(), total=len(test_data), desc="Processing comments"):
                # 真实值
                true_value = int(row[current_attribute]) if pd.notna(row[current_attribute]) else 0
                y_true.append([true_value])
                
                # 预测值（只预测当前属性）
                pred_value = predict_single_attribute(model, tokenizer, row['文本'], prompt, stop, current_attribute, print_debug=print_debug, enable_thinking=enable_thinking)
                y_pred.append([pred_value])
            
            # 计算评估指标
            print("\nCalculating metrics...")
            metrics = calculate_metrics(y_true, all_true_values, all_pred_values, y_pred, current_attribute)
            all_metrics.update(metrics)
            
            # 保存预测结果
            all_results[sheet_name] = {
                'df': df.copy(),
                'y_pred': y_pred,
                'current_attribute': current_attribute
            }
            
            # 输出结果
            print(f"\nResults for {sheet_name}:")
            print(f"\n{current_attribute}:")
            print(f"Precision: {metrics[current_attribute]['Precision']:.3f}")
            print(f"Recall: {metrics[current_attribute]['Recall']:.3f}")
            print(f"F1: {metrics[current_attribute]['F1']:.3f}")
            
        except Exception as e:
            print(f"Error processing sheet {sheet_name}: {str(e)}")
            continue
    
    # 计算总体Micro和Macro指标
    if all_true_values:
        # Micro F1 (全局指标)
        micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
            all_true_values, all_pred_values, average='micro', zero_division='warn'
        )
        
        # Macro F1 (各类别平均)
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            all_true_values, all_pred_values, average='macro', zero_division='warn'
        )
        
        # 添加总体指标
        all_metrics['总体指标'] = {
            'Micro_Precision': micro_precision,
            'Micro_Recall': micro_recall,
            'Micro_F1': micro_f1,
            'Macro_Precision': macro_precision,
            'Macro_Recall': macro_recall,
            'Macro_F1': macro_f1
        }
    
    # 保存所有结果到一个Excel文件
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 保存每个sheet的预测结果
        for sheet_name, data in all_results.items():
            result_df = data['df'].copy()
            y_pred = data['y_pred']
            current_attribute = data['current_attribute']
            
            # 更新预测值
            for i, pred_values in enumerate(y_pred):
                result_df.iloc[i+16, result_df.columns.get_loc(current_attribute)] = pred_values[0]
            
            # 保存完整数据（包含预测结果）
            result_df.to_excel(writer, sheet_name=f"{sheet_name}", index=False)
        
        # 保存合并的评估指标
        metrics_rows = []
        for attr_name, metrics_dict in all_metrics.items():
            if attr_name != '总体指标':
                metrics_rows.append({
                    'Attribute': attr_name,
                    'Type': 'Individual',
                    'Precision': metrics_dict['Precision'],
                    'Recall': metrics_dict['Recall'],
                    'F1': metrics_dict['F1']
                })
        
        # 添加总体指标
        if '总体指标' in all_metrics:
            overall_metrics = all_metrics['总体指标']
            metrics_rows.append({
                'Attribute': 'Micro',
                'Type': 'Overall',
                'Precision': overall_metrics['Micro_Precision'],
                'Recall': overall_metrics['Micro_Recall'],
                'F1': overall_metrics['Micro_F1']
            })
            metrics_rows.append({
                'Attribute': 'Macro',
                'Type': 'Overall',
                'Precision': overall_metrics['Macro_Precision'],
                'Recall': overall_metrics['Macro_Recall'],
                'F1': overall_metrics['Macro_F1']
            })
        
        metrics_df = pd.DataFrame(metrics_rows)
        metrics_df.to_excel(writer, sheet_name="评估指标汇总", index=False)
    
    print(f"\n所有结果已合并保存到 {output_file}")

if __name__ == "__main__":
    import sys
    print_debug = "--debug" in sys.argv
    enable_thinking = "--think" in sys.argv
    main(print_debug=print_debug, enable_thinking=enable_thinking) 