# GroundWiki

<div align="center">

**The Open 5W1H Context Graph Specification & Reference Compiler for Narrative AI, Games, Dynamic Worlds, and Low-Latency Translation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/TunahanBasri/GroundWiki/actions/workflows/ci.yml/badge.svg)](https://github.com/TunahanBasri/GroundWiki/actions/workflows/ci.yml)
[![Spec Version](https://img.shields.io/badge/Spec-v1.0.0%20(Open%20RFC)-emerald.svg)](schemas/v1/wiki.schema.json)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Target Ecosystem](https://img.shields.io/badge/Target_Ecosystem-GroundEar-orange.svg)](https://github.com/TunahanBasri/GroundEar)

[Architecture](#the-groundwiki-solution-3-architectural-mechanisms) ·
[Specification & Schemas](#specification--workflow) ·
[2D Detective Pinboard](#auto-projected-2d-detective-pinboard) ·
[Micro-Benchmarks](#architectural-comparison--micro-benchmarks) ·
[Quickstart](#quickstart)

</div>

---

## A Universal Open Specification: Beyond Subtitles

Born from real-world context bottlenecks in live edge audio translation, **GroundWiki** is an **open, MIT-licensed 5W1H knowledge tensor specification (`.wiki.json` -> `.gwiki.json`) and reference compiler** designed for real-time systems requiring sub-microsecond narrative awareness:

| Domain | Technical Role |
| :--- | :--- |
| **Gaming & Dynamic NPCs** | Powers real-time NPC dialogue and reactive faction memory in 2D/3D game engines within strict frame-tick budgets, recalling clan lineages, moral standing, and shared history. |
| **Autonomous AI Agents & Storytelling** | Replaces heavy vector-database lookups in multi-agent simulations with a compact, deterministic perspective tensor. |
| **Multi-Layer Social & Kinship Hypergraphs** | Models multi-dimensional affinity (kinship/clan + geographic location + institutions/schools + shared events) via pre-compiled graph diffusion. |
| **Real-Time Media & Audio Translation** | Resolves spoken homophone pronouns (`他` vs `她`), dropped subjects, and social honorifics (`sen`/`siz`, `tu`/`vous`) without adding GPU inference latency. |

---

## The Core Problem: Why Media Translation Fails

Standard Neural Machine Translation (NMT) engines (**Meta NLLB-200**, **Google MADLAD-400**) and small local models translate text in isolated, sentence-by-sentence slices. In dramatic media, video games, donghua, and anime, this creates three classic breakdowns:

1. **Spoken Homophone Pronoun Ambiguity:**
   In spoken dialogue, gender is often acoustically identical. For example, in Chinese, the syllable **"tā"** can mean *he* (`他`), *she* (`她`), or *it* (`它`). Without scene-level entity tracking, MT models guess without context.
2. **Dropped Subjects (Pro-Drop):**
   In natural Japanese, Chinese, Korean, and Turkish dialogue, subjects are frequently omitted when evident to human listeners. Isolated translation models often synthesize incorrect pronouns or flip active speaker roles.
3. **Social Hierarchy & Honorifics:**
   Translating generic second-person pronouns into languages with strict social tiers (e.g., *sen* vs. *siz* in Turkish, *tu* vs. *vous* in French, or mentor/disciple honorifics) requires knowing **who is speaking to whom**.

### Why Not Prepend Raw Wiki Articles into the Model?
* **NMT Models Break:** Encoder-decoder translation models (NLLB, MADLAD) **do not support system prompts**. Prepending a 500-word biography into the source sentence increases inference latency from `~60 ms` to `500 ms+` and causes the model to translate the biography onto the screen.
* **Local Generative Models Incur Prefill Overhead:** On 4 GB VRAM laptops running live games or video streams, feeding large context dumps on every subtitle line causes multi-second prompt prefill delays and memory pressure.

---

## The GroundWiki Solution: 3 Architectural Mechanisms

GroundWiki bridges human-curated narrative wikis and real-time translation pipelines through **offline closed-form pre-compilation** and **zero-traversal SIMD vector updates**:

```text
[Human-Friendly Wiki File (.wiki.json)]
          │
          ▼
   gwiki compile  ──►  Closed-Form Graph Diffusion: S_raw = (I - α·Ã)^(-1)
          │
          ▼
[Pre-Compiled Synaptic Bundle (.gwiki.json) — < 64 KB]
          │
          ▼
┌──────────────────────────────────────────────────────────────┐
│ RUNTIME ENGINE (Direct Cache-Line SIMD Vector Update)        │
│                                                              │
│  1. Acoustic STT Hotword List (sherpa-onnx: 0 MB VRAM)       │
│  2. Pre-MT Pronoun & Gender Disambiguation (< 0.2 ms)        │
│  3. Directed Relational Honorific Lookup (< 0.1 ms)          │
│  4. Top-K Micro-Context Injection for Local Models (< 25 tok)│
└──────────────────────────────────────────────────────────────┘
```

### 1. Perspective-Relative Ego-Graphs ("Relativity of Secondary Characters")
In drama and fiction, character importance is **not static**:
> *"To Protagonist A, Mentor B is a core figure. When the scene cuts to the Imperial Court, Mentor B is a distant unknown, and Emperor C takes center stage."*

GroundWiki avoids hardcoded global importance weights. Instead, every entity maintains its own **perspective affinity row** over the cast.

### 2. Closed-Form Synaptic Diffusion Pre-Compilation
Instead of traversing relationship trees during live execution, the GroundWiki compiler (`reference/gwiki.py`) computes multi-hop social connectivity (disciples, sworn siblings, rivals) **once at compile time** using capped row-normalized graph diffusion:

$$\mathbf{S}_{\text{raw}} = (\mathbf{I} - \alpha \tilde{\mathbf{A}})^{-1}, \qquad \mathbf{S}_{i, :} = \frac{\mathbf{S}_{\text{raw}, i, :}}{\mathbf{S}_{\text{raw}, i, i}}$$

Where:
* $\tilde{\mathbf{A}}_{i, :} = \mathbf{A}_{i, :} / \max(1, \|\mathbf{A}_{i, :}\|_1)$ guarantees spectral convergence ($\rho(\alpha \tilde{\mathbf{A}}) \le \alpha < 1$) while preserving weak acquaintance ties.
* $\alpha \in (0, 1)$ (default `0.50`) controls multi-hop relational decay.
* $\mathbf{S}_{i,j}$ encodes the pre-computed attention weight that Entity $i$ assigns to Entity $j$.

### 3. Lightweight Vector Accumulation (SIMD Architecture)
During live runtime, **there are zero graph traversals**. When an entity trigger is matched in an utterance, the engine performs a single vector decay and row addition:

$$\mathbf{w}_{\text{scene}}(t) = \gamma \cdot \mathbf{w}_{\text{scene}}(t-1) + \mathbf{S}_{k, :}$$

* **Execution Footprint:** Sub-microsecond NumPy/SIMD vector update in CPU L1/L2 cache.
* **GPU VRAM Overhead:** **0 MB**.

---

## Auto-Projected 2D Detective Pinboard

<div align="center">

```text
             [CASE FILE: 5W1H — Azure Valley / Mythic Cultivation Era]
                                     │
           ┌─────────────────────────┴─────────────────────────┐
           ▼                                                   ▼
 ┌───────────────────┐     [Blue String: Respect / "Siz"]    ┌───────────────────┐
 │ PROTAGONIST       │ ────────────────────────────────────► │ MENTOR            │
 │ • Name: Kaelen    │   • Honorific: "Elder" -> "Üstat"     │ • Name: Orion     │
 │ • Gender: Male    │ ◄──────────────────────────────────── │ • Gender: Male    │
 └─────────┬─────────┘     [Gold String: Kinship / "Sen"]    └───────────────────┘
           │
           │ [Red String: Rival Adversary]
           ▼
 ┌───────────────────┐
 │ RIVAL             │
 │ • Lady Valeria    │
 │ • Gender: Female  │
 └───────────────────┘
```

</div>

GroundWiki **does not require authors to hardcode 2D pixel coordinates** (`{"x": 120, "y": 250}`). Because `.gwiki.json` stores normalized pairwise synaptic weights, any 2D spring-force visualizer can project characters into an interactive relationship board automatically.

---

## Specification & Workflow

Official JSON Schema Draft 2020-12 definitions are provided in [`schemas/v1/`](schemas/v1/):
* **Source Schema:** [`schemas/v1/wiki.schema.json`](schemas/v1/wiki.schema.json)
* **Compiled Bundle Schema:** [`schemas/v1/compiled.schema.json`](schemas/v1/compiled.schema.json)

### 1. Human-Friendly Wiki Source ([`examples/fantasy_world.wiki.json`](examples/fantasy_world.wiki.json))
Contributors author structured JSON with automatic IDE validation via `$schema`:

```json
{
  "$schema": "../schemas/v1/wiki.schema.json",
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

### 2. Reference Pre-Compilation CLI ([`reference/gwiki.py`](reference/gwiki.py))
Install the reference package (`numpy` only) and compile any `.wiki.json` graph:

```bash
pip install -e .
gwiki compile examples/fantasy_world.wiki.json -o examples/fantasy_world.gwiki.json
gwiki inspect examples/fantasy_world.gwiki.json
```

### 3. Compiled Synaptic Bundle ([`examples/fantasy_world.gwiki.json`](examples/fantasy_world.gwiki.json))
`master_orion` (`index 1`) automatically acquires multi-hop indirect awareness of `blind_seer` (`0.0814`) and `lady_valeria` (`0.0574`) through `kaelen`, while `emperor_solaris` (`strength: 0.05`) remains a distant stranger:

```json
{
  "$schema": "../schemas/v1/compiled.schema.json",
  "version": "1.0.0",
  "alpha": 0.5,
  "entity_index": ["kaelen", "master_orion", "blind_seer", "lady_valeria", "emperor_solaris"],
  "synaptic_matrix_f16": [
    [1.0,    0.1915, 0.1809, 0.1277, 0.0],
    [0.45,   1.0,    0.0814, 0.0574, 0.0],
    [0.0,    0.0,    1.0,    0.0,    0.0],
    [0.0,    0.0,    0.0,    1.0,    0.0],
    [0.0123, 0.0274, 0.0022, 0.0016, 1.0]
  ],
  "relational_rules": {
    "0->1": {
      "type": "disciple_to_mentor",
      "tr_pronoun": "siz",
      "string_color": "blue_hierarchy",
      "honorific": { "Elder": "Üstat Dede" }
    }
  }
}
```

---

## Architectural Comparison & Micro-Benchmarks

> [!NOTE]
> The table below compares typical context-retrieval mechanisms against synthetic NumPy vector accumulation micro-benchmarks measured on an Intel Core i7-12700H (256 entities).

| Engine / Architecture | Mechanism | Typical Latency Pattern | Memory Footprint (256 Entities) |
| :--- | :--- | :--- | :--- |
| **Traditional RAG (Vector DB)** | Cosine similarity embedding query | High (`~10–20 ms`) | High (`> 150 MB`) |
| **Regex Lorebook** | Keyword regex scan + full prompt inject | Moderate (`~3–5 ms`) | Low (`~5 MB`) |
| **SQLite FTS5 Lore** | BM25 + relational query | Low (`~0.1–1.0 ms`) | Low (`~2 MB`) |
| **GroundWiki (`.gwiki.json`)** | **Direct SIMD Row Accumulation** | **Sub-microsecond (`< 0.005 ms`)** | **Compact (`~128 KB` CPU Cache)** |

---

## Quickstart

```python
from gwiki import GroundWikiEngine

engine = GroundWikiEngine.from_file("examples/fantasy_world.gwiki.json", decay=0.70)

# 1. Detect active characters in an incoming transcript line
active = engine.detect_entities("Lady Valeria confronted Kaelen in Azure Valley.")
top_spotlight = engine.step(active, top_k=3)

# 2. Disambiguate spoken 3rd-person gender or directed formality
third_person_gender = engine.dominant_gender(exclude_indices=[0])  # -> "female"
rule = engine.resolve_relation("kaelen", "master_orion")           # -> {"tr_pronoun": "siz", ...}
```

---

## Ecosystem & Target Application: GroundEar

GroundWiki is an **open, MIT-licensed specification** that any subtitle translator, visual novel reader, local model frontend, or game engine can adopt freely.

Its primary desktop integration target is [**GroundEar**](https://github.com/TunahanBasri/GroundEar) *(Source-Available Live Desktop & Game Audio Translator — planned `v1.5+` Lore Hub integration)*:
* **ASR Hotword Boosting (`sherpa-onnx`):** Supplies `.gwiki.json` phonetic hotwords with 0 MB GPU VRAM impact.
* **Pre-MT Pronoun & Honorific Hints (`CTranslate2`):** Disambiguates homophone pronouns and formality rules (`sen`/`siz`) without prompt bloat.
* **Micro-Context Injection (Local `Ollama` Models):** Injects only active spotlight entities (`< 25 tokens`) into local sliding windows.

---

## Roadmap

- [x] **v1.0.0 Open Specification & Schemas:** Formal Draft 2020-12 JSON Schemas (`wiki.schema.json`, `compiled.schema.json`) + MIT Reference Compiler & Runtime (`reference/gwiki.py`).
- [ ] **`wiki2gwiki` Importer:** Automated extractor converting structured wiki infoboxes into `.wiki.json` templates.
- [ ] **Interactive Web Pinboard:** Static HTML5 Canvas 2D spring-force graph viewer hosted on GitHub Pages (`$0` static hosting).
- [ ] **GroundEar `v1.5+` Integration:** Optional one-click `.gwiki.json` Lore Hub loader inside GroundEar.

---

## License

This specification, schemas, and reference compiler are released under the **MIT License** — see [`LICENSE`](LICENSE) for details. Community `.wiki.json` and `.gwiki.json` bundles may be freely created, shared, and embedded in both open-source and commercial applications.
