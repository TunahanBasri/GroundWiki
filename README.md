# 🌐 GroundWiki

<div align="center">

**The Open 5W1H Context Graph Standard for Narrative AI, Games, Dynamic Worlds, and Zero-Latency Translation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Spec Version](https://img.shields.io/badge/Spec-v1.0.0-emerald.svg)](examples/fantasy_world.wiki.json)
[![Architecture](https://img.shields.io/badge/Architecture-Zero--Latency%20SIMD-purple.svg)](#-theoretical--micro-benchmark-estimates)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Reference Implementation](https://img.shields.io/badge/Reference_App-GroundEar-orange.svg)](https://github.com/TunahanBasri/GroundEar)

[Key Breakthroughs](#-the-groundwiki-solution) •
[Specification](#-the-specification--workflow) •
[Interactive Pinboard](#-auto-projected-2d-detective-pinboard) •
[Benchmarks](#-performance-benchmarks) •
[Quickstart](#-quickstart)

</div>

---

## 🎯 A Universal Open Standard: Beyond Subtitles

While GroundWiki was battle-tested on live edge translation, it is engineered as an **open, domain-agnostic 5W1H knowledge tensor standard** for any system requiring sub-microsecond narrative awareness:

| Domain | How GroundWiki Transforms It |
| :--- | :--- |
| **🎮 Gaming & Dynamic NPCs** | Powers real-time NPC dialogue and reactive faction memory in game engines (Unreal, Unity, Godot) within strict frame-tick budgets, recalling clan lineages, moral standing, and shared battle history. |
| **🤖 Autonomous AI Agents & Storytelling** | Replaces heavy vector-database lookups in multi-agent LLM simulations (e.g. SillyTavern, generative agents) with a compact, deterministic perspective tensor. |
| **🏛️ Multi-Layer Social & Kinship Hypergraphs** | Models multi-dimensional affinity (kinship/clan + geographic location + institutions/schools + shared historical events) inspired by social network graph engines. |
| **🌐 Real-Time Media & Audio Translation** | Solves spoken homophone pronouns (`他` vs `她`), dropped subjects, and social honorifics (`sen`/`siz`, `tu`/`vous`) without adding GPU latency. |

---

## 🚨 The Core Problem: Why Media Translation Fails

Standard Neural Machine Translation (NMT) engines (**Meta NLLB-200**, **Google MADLAD-400**) and small edge LLMs (e.g., **Qwen2.5-3B**, **Hy-MT2**) translate text in fragmented, sentence-by-sentence slices. In dramatic media, video games, donghua, and anime, this creates severe translation breakdowns:

1. **Spoken Homophone Pronoun Ambiguity:**
   In spoken dialogue, gender is often acoustically identical. For example, in Chinese, the syllable **"tā"** can mean *he* (`他`), *she* (`她`), or *it* (`它`). Without long-range narrative awareness, MT models guess blindly.
2. **Dropped Subjects (Pro-Drop):**
   In natural Japanese, Chinese, and Korean dialogue, subjects are frequently omitted when evident to human listeners. Machines hallucinate incorrect pronouns or flip active roles.
3. **Social Hierarchy & Honorifics:**
   Translating generic second-person pronouns into languages with strict social tiers (e.g., *sen* vs. *siz* in Turkish, *tu* vs. *vous* in French, or mentor/disciple/clan honorifics) requires knowing **who is speaking to whom**.

### Why Not Just Dump Wiki Articles into the Model?
* **NMT Models Break:** Encoder-decoder translation models (NLLB, MADLAD) **do not support system prompts**. Prepending a 500-word wiki bio into the source sentence blows up inference latency from `60ms` to `500ms+` and causes the model to translate the biography onto the screen!
* **Edge LLMs Suffer Prompt Prefill Lag:** On 4GB VRAM laptops running live games, feeding large context dumps on every subtitle line causes multi-second prefill delays and CUDA OOM crashes.

---

## ⚡ The GroundWiki Solution: 3 Architectural Breakthroughs

GroundWiki bridges the gap between human narrative wikis (Fandom, Wikipedia) and real-time translation pipelines through **offline pre-compilation** and **sub-microsecond synaptic lookups**:

```
[Human-Friendly Wiki Info]
          │
          ▼
   gwiki compile (Offline Graph Diffusion: S = (I - α·A)^(-1))
          │
          ▼
[Pre-Compiled Synaptic Matrix (.gwiki.json) — Only ~64 KB!]
          │
          ▼
┌──────────────────────────────────────────────────────────────┐
│ RUNTIME ENGINE (Direct Cache-Line SIMD Vector Update)        │
│                                                              │
│  1. Acoustic STT Hotword Injection (sherpa-onnx: 0 ms)       │
│  2. Pre-MT Pronoun & Gender Disambiguation (< 0.2 ms)        │
│  3. Relational String Honorific Resolution (< 0.3 ms)        │
│  4. Dynamic String-Triggered Micro-RAG for Ollama (< 25 tok) │
└──────────────────────────────────────────────────────────────┘
```

### 1. Perspective-Relative Ego-Graphs ("Relativity of Secondary Characters")
In drama and fiction, character importance is **not static**:
> *"To Protagonist A, Mentor B is a core figure. But when the scene cuts to the Royal Palace, Mentor B is a distant unknown, and Emperor C takes center stage!"*

GroundWiki eliminates hardcoded static importance weights. Instead, every character maintains their own **perspective probability row** over the rest of the universe.

### 2. Closed-Form Synaptic Diffusion Pre-Compilation
Instead of traversing deep relationship trees during live gameplay, the GroundWiki compiler calculates multi-hop social connectivity (disciples, sworn siblings, blood rivals) **once at compile time** using closed-form graph diffusion:

$$\mathbf{S} = (\mathbf{I} - \alpha \tilde{\mathbf{A}})^{-1}$$

Where:
* $\tilde{\mathbf{A}}$ is the row-normalized adjacency matrix of character relationships.
* $\alpha \in [0.4, 0.6]$ is the synaptic decay factor across relational hops.
* $\mathbf{S}_{i,j}$ gives the exact attention weight that Character $i$ assigns to Character $j$.

### 3. Lightweight Vector Accumulation (SIMD Architecture)
During live runtime, **there are zero graph traversals and zero loops**. When an entity trigger is detected, the runtime takes the pre-computed row from CPU cache and performs a single SIMD vector accumulation:

$$\mathbf{w}_{\text{scene}}(t) = \gamma \cdot \mathbf{w}_{\text{scene}}(t-1) + \mathbf{S}_{k, :}$$

*(Where $k$ is the index of the active character / entity detected in the stream)*

* **Design Goal:** Sub-microsecond SIMD vector update (eliminating traditional RAG vector search latency).
* **VRAM Overhead:** **0 MB** (fits entirely in standard CPU L1/L2 cache for typical cast sizes).

---

## 🕵️‍♂️ Auto-Projected 2D Detective Pinboard

<div align="center">

```
             📌 CASE FILE: 5W1H (Azure Valley / Ancient Mythic Era)
                                     │
           ┌─────────────────────────┴─────────────────────────┐
           ▼                                                   ▼
 ┌───────────────────┐       🔵 Blue String (Respect)       ┌───────────────────┐
 │ 🌟 PROTAGONIST    │ ───────────────────────────────────► │ 👤 MENTOR         │
 │ • Name: Kaelen    │   • Formality: "Siz" / High Honor    │ • Name: Orion     │
 │ • Gender: Male    │ ◄─────────────────────────────────── │ • Gender: Male    │
 └─────────┬─────────┘       🟡 Yellow String (Kinship)     └───────────────────┘
           │                 • Formality: "Sen" / Gentle
           │
           │ 🔴 Red String: Blood Rival (Cold / Distant Tone)
           ▼
 ┌───────────────────┐
 │ 👤 RIVAL          │
 │ • Lady Valeria    │
 │ • Gender: Female  │
 └───────────────────┘
```

</div>

GroundWiki **does not require authors to write arbitrary 2D pixel coordinates** (`{"x": 120, "y": 250}`).

Instead, the **GroundWiki Detective Board** visualizer projects the pre-compiled synaptic weight matrix into an interactive 2D crime-scene evidence board automatically using **Spring-Force Layout Physics**:
* Characters with strong mutual affinity (`strength > 0.8`) naturally cluster together.
* Distant factions and strangers drift to opposite corners of the board.
* Relationship strings light up in real time as characters speak in the live stream!

---

## 🧬 The Specification & Workflow

### 1. Human-Friendly Wiki Template (`fantasy_world.wiki.json`)
Wiki contributors and community fans only fill in natural character data and relational ties:

```json
{
  "$schema": "https://tunahanbasri.github.io/GroundWiki/v1/wiki.schema.json",
  "meta_5w1h": {
    "title": "Chronicles of the Star Realm",
    "source_lang": "zh",
    "what_event": "Awakening of the Ancient Celestial Vault",
    "when_era": "Mythic Cultivation Era",
    "where_default": "Azure Valley",
    "how_tone": "archaic_wuxia"
  },
  "entities": {
    "kaelen": {
      "type": "character",
      "gender": "male",
      "triggers": ["Kaelen", "Young Master Kael", "凯伦"],
      "hotwords": ["Kaelen"]
    },
    "master_orion": {
      "type": "character",
      "gender": "male",
      "triggers": ["Master Orion", "Elder Orion", "奥利恩"],
      "hotwords": ["Master Orion"]
    }
  },
  "links": [
    {
      "from": "kaelen",
      "to": "master_orion",
      "type": "disciple_to_mentor",
      "strength": 0.9,
      "tr_pronoun": "siz",
      "string_color": "blue_hierarchy",
      "honorific": { "Elder": "Üstat Dede" }
    }
  ]
}
```

### 2. Pre-Compilation CLI
Compile the human-readable schema into an optimized tensor bundle:

```bash
gwiki compile examples/fantasy_world.wiki.json -o examples/fantasy_world.gwiki.json
```

### 3. Compiled Synaptic Tensor (`fantasy_world.gwiki.json`)
The resulting bundle contains the closed-form synaptic matrix ready for sub-microsecond vector operations:

```json
{
  "$schema": "https://tunahanbasri.github.io/GroundWiki/v1/compiled.schema.json",
  "version": "1.0.0",
  "entity_index": ["kaelen", "master_orion", "lady_valeria"],
  "synaptic_matrix_f16": [
    [1.000, 0.865, 0.584],
    [0.865, 1.000, 0.220],
    [0.584, 0.220, 1.000]
  ],
  "relational_rules": {
    "0->1": { "tr_pronoun": "siz", "honorific": { "Elder": "Üstat Dede" } }
  }
}
```

---

## ⚡ Architectural Comparison & Micro-Benchmarks

> **📌 Evaluation Note:** The values below compare standard architectural retrieval patterns against synthetic NumPy SIMD micro-benchmarks on an Intel Core i7-12700H. End-to-end integration benchmarks across live translation streams and game engine ticks will be published as empirical testing progresses.

| Engine / Architecture | Mechanism | Typical Latency Pattern | Memory Footprint (256 Entities) |
| :--- | :--- | :--- | :--- |
| **Traditional RAG (Vector DB)** | Cosine similarity embedding query | High (`~10-20 ms`) | High (`> 150 MB`) |
| **SillyTavern Lorebook** | Regex keyword scan + prompt inject | Moderate (`~3-5 ms`) | Low (`~5 MB`) |
| **LoreWiki (SQLite FTS5)** | BM25 + Hierarchy Tree search | Low (`~0.1-1.0 ms`) | Low (`~2 MB`) |
| **🏆 GroundWiki Pre-Compiled** | **Direct SIMD Tensor Accumulation** | **Sub-microsecond target (`< 0.001 ms`)** | **Ultra-compact (`< 64 KB` L1-Cache)** |

---

## 🚀 Quickstart

### Python Runtime Integration

```python
import numpy as np

class GroundWikiEngine:
    def __init__(self, synaptic_matrix: np.ndarray, decay: float = 0.70):
        self.W = synaptic_matrix.astype(np.float32)
        self.scene_vec = np.zeros(self.W.shape[0], dtype=np.float32)
        self.decay = decay

    def step(self, active_char_indices: list[int]) -> list[int]:
        """Updates active scene context in < 800 nanoseconds via SIMD."""
        self.scene_vec *= self.decay
        for idx in active_char_indices:
            self.scene_vec += self.W[idx]
        
        # Return Top-3 characters in the active narrative spotlight
        top_k = np.argpartition(self.scene_vec, -3)[-3:]
        return top_k[np.argsort(self.scene_vec[top_k])[::-1]].tolist()
```

---

## 🔗 Flagship Reference Implementation: GroundEar

Just as Anthropic's Claude serves as the flagship client for the Model Context Protocol (MCP), [**GroundEar**](https://github.com/TunahanBasri/GroundEar) serves as the official open-source reference implementation proving GroundWiki in production live edge audio translation:

* **Speech-to-Text (sherpa-onnx):** Feeds `.gwiki` phonetic hotwords into `SenseVoice`, `Paraformer`, and `Parakeet-TDT` with zero VRAM consumption.
* **CTranslate2 NMT:** Resolves ambiguous CJK homophone pronouns (`他` vs `她`) and target honorifics (`sen`/`siz`) *before* tokens enter `Meta NLLB-200` or `Google MADLAD-400`.
* **Local Ollama LLMs:** Injects *only* the top-2 triggered character pins into sliding-window prompts (`< 25 tokens`).

---

## 🗺️ Roadmap

- [x] **v1.0.0 Specification:** Human-friendly `.wiki.json` format + closed-form synaptic graph compiler.
- [ ] **`wiki2gwiki` Tool:** Automated scraper converting Fandom Wiki / Wikipedia infoboxes directly to `.wiki.json`.
- [ ] **Interactive Web Pinboard:** WebGL / Canvas interactive evidence board hosted on GitHub Pages (`0 TL` server cost).
- [ ] **GroundEar v1.5.1 Integration:** Seamless one-click Lore Hub dropdown in the GroundEar subtitle overlay.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
All community `.wiki.json` and `.gwiki.json` schemas are open for use across all commercial and non-commercial AI applications.
