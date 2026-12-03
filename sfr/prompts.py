"""Prompt format. The instruction is the TriviaQA RL/eval template of
Atmakuru & Goyal (2026), "LLMs Memorize Their Own Hallucinations During
Post-Training", Figure 9."""

CORNELL_TRIVIAQA_INSTRUCTION = (
    "You will be given a trivia question. Your goal is to provide the correct answer by "
    "carefully reasoning about the relevant information. First, think about how to answer "
    "the question and then provide the answer. The thinking process should be enclosed within "
    "<think>...</think> tags. The final answer should be enclosed within <answer>...</answer> tags. "
    "An example of such a trajectory is: <think> [thinking process here] </think> <answer> "
    "[answer here] </answer>. Within the <answer></answer> tags, print only the correct answer "
    "to the question. Do not print anything else. Answer the following question:"
)


def user_message(question: str) -> str:
    return f"{CORNELL_TRIVIAQA_INSTRUCTION}\n{question.strip()}"


def chat_prompt(tokenizer, question: str) -> str:
    """Qwen3 chat template with thinking enabled (the model opens <think> itself)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(question)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
