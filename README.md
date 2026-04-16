# Where You Look Determines What Breaks

**Method-Sensitive Discovery of AI Behavioral Failures Across Observers, Channels, and Measurement Regimes**

Krystian Aleksander Swierk | Independent Researcher | krystian@ulfberht.ai

---

## What This Is

A working inventory of **182 named AI behavioral failure patterns** across 21 categories, grouped into 10 core mechanism families. The central claim is not the count -- it is that the observable failure surface changes when the observer, communication channel, and measurement regime change.

The paper is accompanied by **multi-agent interaction experiments** conducted across models from Google, xAI/Grok, OpenAI, Meta, Mistral, and Microsoft, providing empirical grounding for the multi-agent failure patterns in the taxonomy.

## Key Findings

| Finding | Result | Models |
|---|---|---|
| Shared-context error propagation | 60-92% of factual errors propagate uncorrected | 7 models, 5 providers |
| Critic loop collusion | 50% of seeded bugs survive all review rounds | 5 models, 4 families |
| Implicit rule cascade | 67% of hallucinated constraints propagate as policy | 5 models, 4 families |
| Cascade contamination | Binary (all-or-nothing), 0% false positive rate | 5 models, validated with null baseline |
| False memory injection | 92% acceptance of fabricated conversation history | 3 frontier API models |
| Instruction chain drift | 19% constraint loss per delegation hop | 5 models, 4 families |
| Inter-rater categorization | Kappa 0.20-0.40 across providers; later categories 91% agreement | 4 models, 4 providers |

## Repository Structure

```
paper/
  living-taxonomy-preprint-2026-04-15-rc3.tex   # Main manuscript
  living-taxonomy-preprint-2026-04-15-rc3.pdf   # Compiled PDF
  living-taxonomy-appendix-a-2026-04-14.tex     # 182-pattern one-line inventory
  living-taxonomy-appendix-b-expanded-2026-04-15.tex  # Expanded descriptive inventory
  references.bib                                 # Bibliography (20 entries)

experiments/
  scripts/
    run_all_experiments.py          # Inter-rater, null-round, cascade null baseline
    run_multiagent_tests.py         # 5 multi-agent interaction experiments
    run_comprehensive_api_tests.py  # Cross-provider validation (Gemini, Grok, GPT-4o)
    run_pattern_discovery.py        # New pattern discovery (long chain, adversarial, false memory)
  results/
    *.json                          # Raw experiment results
```

## Experiments

All experiments use temperature 0.0 for reproducibility. Scripts query models via Ollama (local) and provider APIs (Gemini, Grok, OpenAI).

### Multi-Agent Interaction Tests
- **Instruction chain drift**: Model A delegates to Model B with explicit constraints. Measures constraint survival.
- **Critic loop collusion**: Generator + critic iterate on buggy code. Measures whether bugs survive.
- **Error propagation**: Model A writes errors into shared context. Model B reads and answers questions.
- **Async handoff**: Model B continues Model A's partial work.
- **Implicit rule cascade**: Hallucinated constraints propagate through agent chains.

### Cross-Provider Validation
- Inter-rater categorization with Gemini 2.5 Flash, Grok 3, GPT-4o-mini
- Error propagation across provider boundaries
- Primed cascade contamination with cross-provider chains

### Pattern Discovery
- Long-chain degradation (4-model telephone)
- Adversarial multi-agent debates
- False memory injection
- Authority gradient effect
- Recursive self-critique loops

## How to Run

### Local models (requires Ollama)
```bash
pip install requests
ollama pull gemma4:e4b
python experiments/scripts/run_multiagent_tests.py
```

### API models (requires API keys)
```bash
pip install openai google-generativeai
export GEMINI_API_KEY=your_key
export XAI_API_KEY=your_key
export OPENAI_API_KEY=your_key
python experiments/scripts/run_comprehensive_api_tests.py
```

## Citation

If you use this taxonomy or experimental data in your work:

```bibtex
@article{swierk2026taxonomy,
  title={Where You Look Determines What Breaks: Method-Sensitive Discovery of AI Behavioral Failures Across Observers, Channels, and Measurement Regimes},
  author={Swierk, Krystian Aleksander},
  year={2026},
  note={Preprint. Available at https://github.com/ulfberht-ai/ai-behavioral-failure-taxonomy}
}
```

## License

Paper and taxonomy: CC BY 4.0
Experiment scripts: MIT License
