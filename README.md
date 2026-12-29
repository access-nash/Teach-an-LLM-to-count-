# Teach-an-LLM-to-count-
The purpose of this project is to teach an instruction-tuned LLM to perform perfect, step-by-step reasoning for a specific task: counting the occurrences of a letter in a word. It uses  an advanced reinforcement learning (RL) method called Group Relative Policy Optimization (GRPO) to teach the model this behavior.

**GenAI C1 project:** teach an instruction‑tuned LLM to reason step‑by‑step (letter counting with GRPO).

**Main file:** project/starter/gen_ai_fundamentals_project_starter.ipynb

**Approach:**
Chain-of-Thought prompt: the system prompt asks the model to spell the word letter by letter, keep a running count, then answer. It includes a worked example.
Reward functions: simple rule-based checks, so no second model is needed for evaluation.
GRPO training: a 5-step run to check the rewards, then a longer run (max_steps=100) using TRL's GRPOTrainer.
Evaluation: compare the base model with the LoRA-adapted model.

**Reward functions:**
Function	What it scores
numbering_reward_func	+0.5 in-order line number, -0.5 out of order, -1.0 per line past the word length (divided by word length)
spelling_reward_func	+2.0 exact spelling, -0.5 per letter of length difference, -1.0 per extra letter, -0.5 per missing letter
counting_reward_func	+1.0 correct running count, -1.0 incorrect (divided by number of lines); -1 if no lines found
format_reward_func	+0.5 for <reasoning> then <answer> tags, +0.5 if the answer is a whole number
correct_answer_reward_func	+2.0 correct final answer, -1.0 otherwise

**How to run:**:
Open the notebook in a GPU environment.
Run the cells in order. The full training takes about an hour.
The trained adapter is saved as grpo_saved_lora.


**Reward trend during training:**
Correct-answer reward, start vs. end:
Base vs. trained model on the first dataset word:
General knowledge check (e.g. capital of France):

**Limitations:**
The training run is short, so the model may still spell or count incorrectly.
A single factual question is only a light check for forgetting.
