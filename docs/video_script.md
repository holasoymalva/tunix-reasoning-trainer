# Video Script - Teaching LLMs to Show Their Work with Tunix

**Duration**: 3 minutes  
**Target Audience**: Developers interested in training reasoning models

---

## Opening (0:00 - 0:20)

**[Visual: Title card with project name and logo]**

**Narrator**: "Hi everyone! Today I'm going to show you how to teach language models to show their work using Tunix, Google's new JAX-native library for LLM post-training."

**[Visual: Example of model output with reasoning trace]**

"Most language models can give you answers, but they don't explain how they got there. Let's change that."

---

## Problem Statement (0:20 - 0:45)

**[Visual: Split screen - left shows simple answer, right shows reasoning + answer]**

**Narrator**: "The problem is simple: we want models that don't just output answers, but show their step-by-step reasoning process in a consistent format."

**[Visual: Show the target format]**
```
<reasoning>
Step-by-step thinking process
</reasoning>
<answer>
Final answer
</answer>
```

"This makes models more transparent, trustworthy, and valuable."

---

## Solution Overview (0:45 - 1:15)

**[Visual: Architecture diagram showing the training pipeline]**

**Narrator**: "Our solution uses GRPO - Group Relative Policy Optimization - to train Gemma models on reasoning tasks."

**[Visual: Show the four components]**

"We designed a reward function with four components:
1. Format compliance - does it follow the structure?
2. Reasoning quality - is the thinking clear and logical?
3. Answer correctness - is the final answer right?
4. Conciseness - is it efficient without being verbose?"

**[Visual: Show weights: 20%, 40%, 30%, 10%]**

---

## Training Process (1:15 - 2:00)

**[Visual: Screen recording of Kaggle notebook]**

**Narrator**: "The training process is straightforward. First, we load our datasets - GSM8K for math, ARC for reasoning, and custom creative prompts."

**[Visual: Show data loading code]**

"Then we configure our model - Gemma2 2B - and set up the GRPO trainer."

**[Visual: Show configuration]**

"During training, for each prompt, we sample multiple outputs, compute rewards, and update the model to favor better reasoning."

**[Visual: Show training progress with metrics]**

"The entire process takes about 6-8 hours on a single Kaggle TPU."

---

## Results (2:00 - 2:30)

**[Visual: Show evaluation metrics and graphs]**

**Narrator**: "The results are impressive. We achieved over 90% format compliance, meaning the model consistently follows our required structure."

**[Visual: Show example outputs side by side]**

"More importantly, the reasoning quality improved dramatically. Look at these examples - the model now shows clear, step-by-step thinking before arriving at answers."

**[Visual: Show before/after comparison]**

"On math problems, we maintained competitive accuracy while adding transparent reasoning traces."

---

## Key Takeaways (2:30 - 2:50)

**[Visual: Bullet points appearing on screen]**

**Narrator**: "Here are the key takeaways:

1. GRPO is efficient - works on a single TPU session
2. Reward design matters - balance format, reasoning, and correctness
3. The approach generalizes - works across math, code, and creative tasks
4. It's reproducible - all code and configs are open source"

**[Visual: GitHub repository link]**

---

## Closing (2:50 - 3:00)

**[Visual: Final results and call to action]**

**Narrator**: "All the code, notebooks, and documentation are available in the GitHub repository linked below. Try it yourself, experiment with different reward functions, and let's make reasoning models more accessible for everyone!"

**[Visual: Thank you screen with links]**

"Thanks for watching, and happy hacking!"

---

## B-Roll Suggestions

- Code snippets being typed
- Training metrics updating in real-time
- Model generating responses
- Comparison of good vs bad reasoning traces
- Kaggle notebook interface
- TPU utilization graphs

## Graphics Needed

1. Title card with project branding
2. Target format visualization
3. Architecture diagram (data → model → GRPO → trained model)
4. Reward function breakdown (pie chart or bar graph)
5. Training timeline (9-hour session breakdown)
6. Results dashboard (metrics, graphs, examples)
7. Before/after comparison
8. Call-to-action screen with links

## Audio Notes

- Use upbeat, professional background music
- Keep narration pace moderate (not too fast)
- Add subtle sound effects for transitions
- Ensure clear audio quality

## Links to Include

- GitHub repository
- Kaggle notebook
- Tunix documentation
- Competition page
- Contact information

---

## Production Checklist

- [ ] Record narration
- [ ] Capture screen recordings
- [ ] Create graphics/animations
- [ ] Edit video
- [ ] Add background music
- [ ] Add captions/subtitles
- [ ] Review for clarity
- [ ] Export in high quality (1080p minimum)
- [ ] Upload to platform
- [ ] Add to Kaggle writeup
