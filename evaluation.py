import os
import ast
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)
load_dotenv()
def run_evaluation():
    df = pd.read_csv("ragas_dataset.csv")
    df["retrieved_contexts"] = df["retrieved_contexts"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    dataset = Dataset.from_pandas(df)
    groq_llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0
    )
    evaluator_llm = LangchainLLMWrapper(groq_llm)
    ollama_embeddings = OllamaEmbeddings(
        model="mxbai-embed-large:latest"
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        ollama_embeddings
    )
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ]
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )
    results_df = result.to_pandas()
    results_df.to_csv("ragas_results.csv", index=False)
    scores = {}
    for metric in metrics:
        metric_name = metric.name
        scores[metric_name] = float(
            results_df[metric_name].mean()
        )
    return scores


if __name__ == "__main__":
    evaluation_scores = run_evaluation()
    print(evaluation_scores)
