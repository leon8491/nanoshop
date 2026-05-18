# 修改导入部分
from tqdm.auto import tqdm
import pandas as pd
from typing import Optional, List, Tuple
import json
import os
from pathlib import Path
import random
import datasets

try:
    from IPython.display import display
except ImportError:
    display = print

pd.set_option("display.max_colwidth", None)

# 保存目录：保存已经生成好的中间结果和最终数据集
SAVE_DIR = Path("rag_eval_outputs")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# 加载知识库数据集
ds = datasets.load_dataset("m-ric/huggingface_doc", split="train")

print(ds)
print(ds[0])

# 新的导入方式
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LangchainDocument

langchain_docs = [
    LangchainDocument(page_content=doc["text"], metadata={"source": doc["source"]})
    for doc in tqdm(ds)
]

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200,
    add_start_index=True,
    separators=["\n\n", "\n", ".", " ", ""],
)

docs_processed = []
for doc in langchain_docs:
    docs_processed += text_splitter.split_documents([doc])

from huggingface_hub import InferenceClient

# 最小修改：不要把 token 写死在代码里，先在终端 export HF_TOKEN="你的新token"
if "HF_TOKEN" not in os.environ:
    raise RuntimeError('请先在终端设置 Hugging Face token：export HF_TOKEN="你的新token"')

repo_id = "openai/gpt-oss-20b"

llm_client = InferenceClient(
    provider="auto",
    api_key=os.environ["HF_TOKEN"],
    timeout=120,
)


def call_llm(inference_client: InferenceClient, prompt: str):
    response = inference_client.chat.completions.create(
        model=repo_id,
        messages=[
            {"role": "user", "content": prompt},
        ],
        max_tokens=1000,
    )
    return response.choices[0].message.content


print(call_llm(llm_client, "This is a test context. Reply with one short sentence."))

QA_generation_prompt = """
Your task is to write a factoid question and an answer given a context.
Your factoid question should be answerable with a specific, concise piece of factual information from the context.
Your factoid question should be formulated in the same style as questions users could ask in a search engine.
This means that your factoid question MUST NOT mention something like "according to the passage" or "context".

Provide your answer as follows:

Output:::
Factoid question: (your factoid question)
Answer: (your answer to the factoid question)

Now here is the context.

Context: {context}\n
Output:::"""

N_GENERATIONS = 10  # We intentionally generate only 10 QA couples here for cost and time considerations

print(f"Generating {N_GENERATIONS} QA couples...")

outputs = []
for sampled_context in tqdm(random.sample(docs_processed, N_GENERATIONS)):
    # Generate QA couple
    output_QA_couple = call_llm(
        llm_client, QA_generation_prompt.format(context=sampled_context.page_content)
    )
    try:
        question = output_QA_couple.split("Factoid question: ")[-1].split("Answer: ")[0].strip()
        answer = output_QA_couple.split("Answer: ")[-1].strip()
        assert len(answer) < 300, "Answer is too long"
        outputs.append(
            {
                "context": sampled_context.page_content,
                "question": question,
                "answer": answer,
                "source_doc": sampled_context.metadata["source"],
            }
        )
        # 保存已经生成好的 QA，避免中途报错全部丢失
        pd.DataFrame(outputs).to_json(
            SAVE_DIR / "qa_outputs_raw.jsonl",
            orient="records",
            lines=True,
            force_ascii=False,
        )
    except Exception:
        continue

display(pd.DataFrame(outputs).head(1))

question_groundedness_critique_prompt = """
You will be given a context and a question.
Your task is to provide a 'total rating' scoring how well one can answer the given question unambiguously with the given context.
Give your answer on a scale of 1 to 5, where 1 means that the question is not answerable at all given the context, and 5 means that the question is clearly and unambiguously answerable with the context.

Provide your answer as follows:

Answer:::
Evaluation: (your rationale for the rating, as a text)
Total rating: (your rating, as a number between 1 and 5)

You MUST provide values for 'Evaluation:' and 'Total rating:' in your answer.

Now here are the question and context.

Question: {question}\n
Context: {context}\n
Answer::: """

question_relevance_critique_prompt = """
You will be given a question.
Your task is to provide a 'total rating' representing how useful this question can be to machine learning developers building NLP applications with the Hugging Face ecosystem.
Give your answer on a scale of 1 to 5, where 1 means that the question is not useful at all, and 5 means that the question is extremely useful.

Provide your answer as follows:

Answer:::
Evaluation: (your rationale for the rating, as a text)
Total rating: (your rating, as a number between 1 and 5)

You MUST provide values for 'Evaluation:' and 'Total rating:' in your answer.

Now here is the question.

Question: {question}\n
Answer::: """

question_standalone_critique_prompt = """
You will be given a question.
Your task is to provide a 'total rating' representing how context-independant this question is.
Give your answer on a scale of 1 to 5, where 1 means that the question depends on additional information to be understood, and 5 means that the question makes sense by itself.
For instance, if the question refers to a particular setting, like 'in the context' or 'in the document', the rating must be 1.
The questions can contain obscure technical nouns or acronyms like Gradio, Hub, Hugging Face or Space and still be a 5: it must simply be clear to an operator with access to documentation what the question is about.

For instance, "What is the name of the checkpoint from which the ViT model is imported?" should receive a 1, since there is an implicit mention of a context, thus the question is not independant from the context.

Provide your answer as follows:

Answer:::
Evaluation: (your rationale for the rating, as a text)
Total rating: (your rating, as a number between 1 and 5)

You MUST provide values for 'Evaluation:' and 'Total rating:' in your answer.

Now here is the question.

Question: {question}\n
Answer::: """


print("Generating critique for each QA couple...")
for output in tqdm(outputs):
    evaluations = {
        "groundedness": call_llm(
            llm_client,
            question_groundedness_critique_prompt.format(
                context=output["context"], question=output["question"]
            ),
        ),
        "relevance": call_llm(
            llm_client,
            question_relevance_critique_prompt.format(question=output["question"]),
        ),
        "standalone": call_llm(
            llm_client,
            question_standalone_critique_prompt.format(question=output["question"]),
        ),
    }
    try:
        for criterion, evaluation in evaluations.items():
            score, eval_text = (
                int(evaluation.split("Total rating: ")[-1].strip().split()[0]),
                evaluation.split("Total rating: ")[-2].split("Evaluation: ")[1].strip(),
            )
            output.update(
                {
                    f"{criterion}_score": score,
                    f"{criterion}_eval": eval_text,
                }
            )
        # 保存已经打分的数据，避免中途报错全部丢失
        pd.DataFrame(outputs).to_json(
            SAVE_DIR / "qa_outputs_with_critiques.jsonl",
            orient="records",
            lines=True,
            force_ascii=False,
        )
    except Exception:
        continue

pd.set_option("display.max_colwidth", None)

generated_questions = pd.DataFrame.from_dict(outputs)

score_cols = ["groundedness_score", "relevance_score", "standalone_score"]
for col in score_cols:
    if col not in generated_questions.columns:
        generated_questions[col] = 0

display_cols = ["question", "answer", "groundedness_score", "relevance_score", "standalone_score"]

print("Evaluation dataset before filtering:")
if len(generated_questions) > 0:
    display(generated_questions[display_cols])
else:
    print("No generated questions.")

generated_questions = generated_questions.loc[
    (generated_questions["groundedness_score"] >= 4)
    & (generated_questions["relevance_score"] >= 4)
    & (generated_questions["standalone_score"] >= 4)
]

print("============================================")
print("Final evaluation dataset:")
if len(generated_questions) > 0:
    display(generated_questions[display_cols])
else:
    print("No rows passed filtering.")

eval_dataset = datasets.Dataset.from_pandas(
    generated_questions, split="train", preserve_index=False
)

# 保存最终已经做好的数据集
pd.DataFrame(generated_questions).to_csv(SAVE_DIR / "eval_dataset.csv", index=False)
pd.DataFrame(generated_questions).to_json(
    SAVE_DIR / "eval_dataset.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)
eval_dataset.save_to_disk(str(SAVE_DIR / "eval_dataset_hf"))

print(f"Saved raw QA to: {SAVE_DIR / 'qa_outputs_raw.jsonl'}")
print(f"Saved scored QA to: {SAVE_DIR / 'qa_outputs_with_critiques.jsonl'}")
print(f"Saved final CSV to: {SAVE_DIR / 'eval_dataset.csv'}")
print(f"Saved final JSONL to: {SAVE_DIR / 'eval_dataset.jsonl'}")
print(f"Saved final Hugging Face Dataset to: {SAVE_DIR / 'eval_dataset_hf'}")
