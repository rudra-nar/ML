"""
Research Paper Domain Classifier — MLP Training Script
=======================================================
Standalone script that trains a frozen-encoder MLP classifier on 203k ArXiv papers.
Predicts domain from title + abstract only.

Training time: ~8 minutes on GPU (T4), ~25 minutes on CPU

Usage
-----
    # Train
    python train_mlp_classifier.py --train

    # Predict
    python train_mlp_classifier.py --predict \\
        --title "Attention Is All You Need" \\
        --abstract "We propose the Transformer..."

    # Evaluate on test set
    python train_mlp_classifier.py --evaluate

    # Demo
    python train_mlp_classifier.py --demo

Python API
----------
    from train_mlp_classifier import PaperClassifier

    clf = PaperClassifier.load()
    
    result = clf.predict(
        title="Your paper title",
        abstract="Your paper abstract",
        top_k=3
    )
    
    print(result["primary_label"])     # "Machine Learning"
    print(result["confidence"])        # 0.872
    print(result["top_predictions"])   # [{"label": ..., "confidence": ...}, ...]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer
from datasets import load_dataset

warnings.filterwarnings("ignore")


# =============================================================================
# Configuration
# =============================================================================

class Config:
    # Model
    ENCODER_MODEL = "all-MiniLM-L6-v2"    # 384-dim sentence encoder
    EMBED_DIM     = 384
    SEP_TOKEN     = " [SEP] "              # joins title + abstract

    # Dataset
    DATASET_NAME  = "TimSchopf/arxiv_categories"
    MIN_ABSTRACT  = 40                     # skip abstracts shorter than this

    # MLP architecture
    MLP_HIDDEN    = 512
    MLP_DROPOUT   = 0.3

    # Training
    MLP_LR        = 3e-4
    MLP_EPOCHS    = 20
    MLP_BATCH     = 256
    MLP_PATIENCE  = 4                      # early stopping patience

    # Save paths
    MLP_WEIGHTS   = Path("clf_mlp.pt")
    LABEL_MAP     = Path("clf_labels.json")


# =============================================================================
# ArXiv Category → Human-Readable Domain Label
# =============================================================================

ARXIV_TO_LABEL: Dict[str, str] = {
    # Computer Science
    "cs.AI": "Artificial Intelligence",
    "cs.AR": "Computer Architecture & Hardware",
    "cs.CC": "Computational Complexity",
    "cs.CE": "Computational Engineering & Finance",
    "cs.CG": "Computational Geometry",
    "cs.CL": "Natural Language Processing",
    "cs.CR": "Cybersecurity & Cryptography",
    "cs.CV": "Computer Vision & Pattern Recognition",
    "cs.CY": "Computers & Society",
    "cs.DB": "Databases & Information Systems",
    "cs.DC": "Distributed & Parallel Computing",
    "cs.DL": "Digital Libraries",
    "cs.DM": "Discrete Mathematics",
    "cs.DS": "Data Structures & Algorithms",
    "cs.ET": "Emerging Technologies",
    "cs.FL": "Formal Languages & Automata",
    "cs.GL": "General Computer Science",
    "cs.GR": "Computer Graphics & Visualization",
    "cs.GT": "Game Theory & Economics",
    "cs.HC": "Human-Computer Interaction",
    "cs.IR": "Information Retrieval",
    "cs.IT": "Information Theory",
    "cs.LG": "Machine Learning",
    "cs.LO": "Logic in Computer Science",
    "cs.MA": "Multi-Agent Systems",
    "cs.MM": "Multimedia",
    "cs.MS": "Mathematical Software",
    "cs.NA": "Numerical Analysis",
    "cs.NE": "Neural & Evolutionary Computing",
    "cs.NI": "Networking & Internet Architecture",
    "cs.OH": "Other Computer Science",
    "cs.OS": "Operating Systems",
    "cs.PF": "Performance & Benchmarking",
    "cs.PL": "Programming Languages",
    "cs.RO": "Robotics",
    "cs.SC": "Scientific Computing",
    "cs.SD": "Sound & Music",
    "cs.SE": "Software Engineering",
    "cs.SI": "Social & Information Networks",
    "cs.SY": "Systems & Control",
    
    # Mathematics
    "math.AC": "Commutative Algebra",
    "math.AG": "Algebraic Geometry",
    "math.AP": "Analysis of PDEs",
    "math.AT": "Algebraic Topology",
    "math.CA": "Classical Analysis & ODEs",
    "math.CO": "Combinatorics",
    "math.CT": "Category Theory",
    "math.CV": "Complex Variables",
    "math.DG": "Differential Geometry",
    "math.DS": "Dynamical Systems",
    "math.FA": "Functional Analysis",
    "math.GM": "General Mathematics",
    "math.GN": "General Topology",
    "math.GR": "Group Theory",
    "math.GT": "Geometric Topology",
    "math.HO": "History & Overview of Mathematics",
    "math.IT": "Information Theory",
    "math.KT": "K-Theory & Homology",
    "math.LO": "Mathematical Logic & Foundations",
    "math.MG": "Metric Geometry",
    "math.MP": "Mathematical Physics",
    "math.NA": "Numerical Analysis",
    "math.NT": "Number Theory",
    "math.OA": "Operator Algebras",
    "math.OC": "Optimization & Control",
    "math.PR": "Probability",
    "math.QA": "Quantum Algebra",
    "math.RA": "Rings & Algebras",
    "math.RT": "Representation Theory",
    "math.SG": "Symplectic Geometry",
    "math.SP": "Spectral Theory",
    "math.ST": "Statistics Theory",
    
    # Statistics
    "stat.AP": "Applied Statistics",
    "stat.CO": "Computational Statistics",
    "stat.ME": "Statistical Methodology",
    "stat.ML": "Statistical Machine Learning",
    "stat.OT": "Other Statistics",
    "stat.TH": "Statistics Theory",
    
    # Physics
    "astro-ph.CO": "Astrophysics — Cosmology",
    "astro-ph.EP": "Astrophysics — Earth & Planetary",
    "astro-ph.GA": "Astrophysics — Galaxies",
    "astro-ph.HE": "Astrophysics — High Energy",
    "astro-ph.IM": "Astrophysics — Instrumentation & Methods",
    "astro-ph.SR": "Astrophysics — Solar & Stellar",
    "cond-mat.dis-nn":    "Condensed Matter — Disordered Systems",
    "cond-mat.mes-hall":  "Condensed Matter — Mesoscale & Nanoscale",
    "cond-mat.mtrl-sci":  "Condensed Matter — Materials Science",
    "cond-mat.other":     "Condensed Matter — Other",
    "cond-mat.quant-gas": "Condensed Matter — Quantum Gases",
    "cond-mat.soft":      "Condensed Matter — Soft Matter",
    "cond-mat.stat-mech": "Condensed Matter — Statistical Mechanics",
    "cond-mat.str-el":    "Condensed Matter — Strongly Correlated Electrons",
    "cond-mat.supr-con":  "Condensed Matter — Superconductivity",
    "gr-qc":   "General Relativity & Quantum Cosmology",
    "hep-ex":  "High Energy Physics — Experiment",
    "hep-lat": "High Energy Physics — Lattice",
    "hep-ph":  "High Energy Physics — Phenomenology",
    "hep-th":  "High Energy Physics — Theory",
    "math-ph": "Mathematical Physics",
    "nlin.AO": "Nonlinear Sciences — Adaptation & Self-Organization",
    "nlin.CD": "Nonlinear Sciences — Chaotic Dynamics",
    "nlin.CG": "Nonlinear Sciences — Cellular Automata & Lattice Gases",
    "nlin.PS": "Nonlinear Sciences — Pattern Formation",
    "nlin.SI": "Nonlinear Sciences — Exactly Solvable Systems",
    "nucl-ex": "Nuclear Physics — Experiment",
    "nucl-th": "Nuclear Physics — Theory",
    "physics.acc-ph":   "Physics — Accelerator Physics",
    "physics.ao-ph":    "Physics — Atmospheric & Oceanic",
    "physics.app-ph":   "Physics — Applied Physics",
    "physics.atm-clus": "Physics — Atomic & Molecular Clusters",
    "physics.atom-ph":  "Physics — Atomic Physics",
    "physics.bio-ph":   "Physics — Biological Physics",
    "physics.chem-ph":  "Physics — Chemical Physics",
    "physics.class-ph": "Physics — Classical Physics",
    "physics.comp-ph":  "Physics — Computational Physics",
    "physics.data-an":  "Physics — Data Analysis & Statistics",
    "physics.ed-ph":    "Physics — Physics Education",
    "physics.flu-dyn":  "Physics — Fluid Dynamics",
    "physics.gen-ph":   "Physics — General Physics",
    "physics.geo-ph":   "Physics — Geophysics",
    "physics.hist-ph":  "Physics — History & Philosophy of Physics",
    "physics.ins-det":  "Physics — Instrumentation & Detectors",
    "physics.med-ph":   "Physics — Medical Physics",
    "physics.optics":   "Physics — Optics",
    "physics.plasm-ph": "Physics — Plasma Physics",
    "physics.pop-ph":   "Physics — Popular Physics",
    "physics.soc-ph":   "Physics — Physics & Society",
    "physics.space-ph": "Physics — Space Physics",
    "quant-ph": "Quantum Physics",
    
    # Quantitative Biology
    "q-bio.BM": "Biomolecules",
    "q-bio.CB": "Cell Behavior",
    "q-bio.GN": "Genomics",
    "q-bio.MN": "Molecular Networks",
    "q-bio.NC": "Neurons & Cognition",
    "q-bio.OT": "Other Quantitative Biology",
    "q-bio.PE": "Populations & Evolution",
    "q-bio.QM": "Quantitative Methods in Biology",
    "q-bio.SC": "Subcellular Processes",
    "q-bio.TO": "Tissues & Organs",
    
    # Quantitative Finance
    "q-fin.CP": "Computational Finance",
    "q-fin.EC": "Economics",
    "q-fin.GN": "General Finance",
    "q-fin.MF": "Mathematical Finance",
    "q-fin.PM": "Portfolio Management",
    "q-fin.PR": "Pricing of Securities",
    "q-fin.RM": "Risk Management",
    "q-fin.ST": "Statistical Finance",
    "q-fin.TR": "Trading & Market Microstructure",
    
    # Electrical Engineering
    "eess.AS": "Audio & Speech Processing",
    "eess.IV": "Image & Video Processing",
    "eess.SP": "Signal Processing",
    "eess.SY": "Systems & Control",
    
    # Economics
    "econ.EM": "Econometrics",
    "econ.GN": "General Economics",
    "econ.TH": "Theoretical Economics",
}

ALL_LABELS = sorted(set(ARXIV_TO_LABEL.values()))
N_CLASSES  = len(ALL_LABELS)


# =============================================================================
# Helper Functions
# =============================================================================

def parse_leaf(path: str) -> Optional[str]:
    """Extract ArXiv leaf code from hierarchical path.
    
    'Physics Archive->astro-ph->astro-ph.EP' → 'astro-ph.EP'
    """
    return path.split("->")[-1].strip() if path else None


def make_input(title: str, abstract: str) -> str:
    """Combine title + abstract into single encoder input."""
    return f"{title.strip()}{Config.SEP_TOKEN}{abstract.strip()}"


def build_mlp(n_classes: int) -> nn.Module:
    """Build 2-layer MLP classifier head.
    
    Architecture:
        384 → LayerNorm → GELU → Dropout(0.3)
            → 512 → GELU → Dropout(0.3)
            → 256 → n_classes
    """
    return nn.Sequential(
        nn.Linear(Config.EMBED_DIM, Config.MLP_HIDDEN),
        nn.LayerNorm(Config.MLP_HIDDEN),
        nn.GELU(),
        nn.Dropout(Config.MLP_DROPOUT),
        nn.Linear(Config.MLP_HIDDEN, Config.MLP_HIDDEN // 2),
        nn.GELU(),
        nn.Dropout(Config.MLP_DROPOUT),
        nn.Linear(Config.MLP_HIDDEN // 2, n_classes),
    )


# =============================================================================
# Dataset Loading
# =============================================================================

def load_dataset_splits():
    """Download and parse TimSchopf/arxiv_categories dataset.
    
    Returns
    -------
    (tr_x, tr_y, va_x, va_y, te_x, te_y, label2idx)
        Each x is a list of strings (title + abstract concatenated).
        Each y is a list of integer label indices.
        label2idx maps label string → index.
    """
    print(f"Downloading '{Config.DATASET_NAME}' ...")
    raw_ds = load_dataset(Config.DATASET_NAME, trust_remote_code=True)
    
    label2idx = {lbl: i for i, lbl in enumerate(ALL_LABELS)}
    
    tr_x, tr_y = [], []
    va_x, va_y = [], []
    te_x, te_y = [], []
    
    for split, tx, ty in [("train",      tr_x, tr_y),
                           ("validation", va_x, va_y),
                           ("test",       te_x, te_y)]:
        for row in raw_ds[split]:
            abstract = (row.get("abstract") or "").strip()
            if len(abstract) < Config.MIN_ABSTRACT:
                continue
            
            title    = (row.get("title") or "").strip()
            raw_cats = row.get("categories") or []
            if isinstance(raw_cats, str):
                raw_cats = [raw_cats]
            
            # Use first valid category as primary label
            label = None
            for path in raw_cats:
                leaf = parse_leaf(str(path))
                if leaf and leaf in ARXIV_TO_LABEL:
                    label = label2idx[ARXIV_TO_LABEL[leaf]]
                    break
            if label is None:
                continue
            
            tx.append(make_input(title, abstract))
            ty.append(label)
        
        print(f"  {split:>12}: {len(tx):>6} papers")
    
    print(f"\n✅ Dataset ready — {N_CLASSES} classes, {len(tr_x):,} training examples")
    return tr_x, tr_y, va_x, va_y, te_x, te_y, label2idx


# =============================================================================
# Training
# =============================================================================

def train_mlp(tr_x, tr_y, va_x, va_y, device):
    """Train frozen-encoder MLP classifier.
    
    1. Embed all texts once with frozen SentenceTransformer
    2. Train 2-layer MLP on fixed embeddings
    3. Save best model based on validation loss
    
    Returns trained MLP and encoder.
    """
    print("\n" + "="*60)
    print("Training Mode: Frozen Encoder + MLP")
    print("="*60)
    print(f"Device: {device}")
    
    # 1. Load encoder and embed all texts
    encoder = SentenceTransformer(Config.ENCODER_MODEL)
    
    print("\nEmbedding training set ...")
    tr_emb = encoder.encode(
        tr_x,
        batch_size=512,
        show_progress_bar=True,
        normalize_embeddings=True,
        device=str(device),
    ).astype(np.float32)
    
    print("Embedding validation set ...")
    va_emb = encoder.encode(
        va_x,
        batch_size=512,
        show_progress_bar=True,
        normalize_embeddings=True,
        device=str(device),
    ).astype(np.float32)
    
    # 2. Build data loaders
    tr_loader = DataLoader(
        TensorDataset(torch.tensor(tr_emb), torch.tensor(tr_y, dtype=torch.long)),
        batch_size=Config.MLP_BATCH,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(torch.tensor(va_emb), torch.tensor(va_y, dtype=torch.long)),
        batch_size=Config.MLP_BATCH,
    )
    
    # 3. Model, loss, optimizer
    mlp = build_mlp(N_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=Config.MLP_LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.MLP_EPOCHS)
    
    # 4. Training loop with early stopping
    print(f"\nTraining for up to {Config.MLP_EPOCHS} epochs (patience={Config.MLP_PATIENCE}) ...\n")
    
    best_val_loss  = float("inf")
    patience_count = 0
    best_state     = None
    final_acc      = 0.0
    
    for epoch in range(1, Config.MLP_EPOCHS + 1):
        # Train
        mlp.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(mlp(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(tr_loader.dataset)
        
        # Validate
        mlp.eval()
        va_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits  = mlp(xb)
                va_loss += criterion(logits, yb).item() * len(xb)
                correct += (logits.argmax(1) == yb).sum().item()
                total   += len(xb)
        va_loss  /= len(va_loader.dataset)
        final_acc = correct / total
        scheduler.step()
        
        print(f"  Epoch {epoch:>2}/{Config.MLP_EPOCHS} | "
              f"train_loss={tr_loss:.4f} | "
              f"val_loss={va_loss:.4f} | "
              f"val_acc={final_acc:.4f}")
        
        # Early stopping
        if va_loss < best_val_loss:
            best_val_loss  = va_loss
            patience_count = 0
            best_state     = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= Config.MLP_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    # 5. Restore best model
    mlp.load_state_dict(best_state)
    mlp.eval()
    
    # 6. Save
    torch.save({
        "model_state": mlp.state_dict(),
        "n_classes":   N_CLASSES,
        "embed_dim":   Config.EMBED_DIM,
        "hidden":      Config.MLP_HIDDEN,
    }, Config.MLP_WEIGHTS)
    
    with open(Config.LABEL_MAP, "w") as f:
        json.dump(ALL_LABELS, f, indent=2)
    
    print(f"\n✅ MLP weights saved → {Config.MLP_WEIGHTS}")
    print(f"✅ Label map saved   → {Config.LABEL_MAP}")
    print(f"   Best val accuracy: {final_acc:.4f}")
    
    return mlp, encoder


# =============================================================================
# PaperClassifier — Inference API
# =============================================================================

class PaperClassifier:
    """
    Predict research paper domain from title + abstract.
    
    Usage
    -----
        clf = PaperClassifier.load()
        
        result = clf.predict(
            title="Attention Is All You Need",
            abstract="We propose the Transformer...",
            top_k=3
        )
        
        print(result["primary_label"])      # "Natural Language Processing"
        print(result["confidence"])         # 0.934
        print(result["top_predictions"])    # [{"label": ..., "confidence": ...}, ...]
        
        # Batch prediction
        results = clf.predict_batch([
            {"title": "...", "abstract": "..."},
            {"title": "...", "abstract": "..."},
        ], top_k=3)
    """
    
    def __init__(self, mlp, encoder, labels: List[str], device):
        self._mlp     = mlp
        self._encoder = encoder
        self._labels  = labels
        self._device  = device
    
    @classmethod
    def load(cls):
        """Load a trained MLP model from disk."""
        if not Config.MLP_WEIGHTS.exists():
            raise FileNotFoundError(
                f"No trained model found at {Config.MLP_WEIGHTS}. "
                "Run with --train first."
            )
        if not Config.LABEL_MAP.exists():
            raise FileNotFoundError(
                f"No label map found at {Config.LABEL_MAP}. "
                "Run with --train first."
            )
        
        print(f"Loading model from {Config.MLP_WEIGHTS} ...")
        
        # Load labels
        with open(Config.LABEL_MAP) as f:
            labels = json.load(f)
        
        # Load MLP
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(Config.MLP_WEIGHTS, map_location=device, weights_only=False)
        mlp = build_mlp(checkpoint["n_classes"]).to(device)
        mlp.load_state_dict(checkpoint["model_state"])
        mlp.eval()
        
        # Load encoder
        encoder = SentenceTransformer(Config.ENCODER_MODEL)
        
        print(f"✅ Model loaded ({len(labels)} classes)")
        return cls(mlp, encoder, labels, device)
    
    def _probs(self, texts: List[str]) -> np.ndarray:
        """Return softmax probability matrix (n_texts, n_classes)."""
        embs = self._encoder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            device=str(self._device),
            batch_size=256,
        )
        with torch.no_grad():
            logits = self._mlp(torch.tensor(embs, dtype=torch.float32).to(self._device))
            return F.softmax(logits, dim=-1).cpu().numpy()
    
    def predict(self, title: str, abstract: str, top_k: int = 3) -> dict:
        """
        Predict domain for a single paper.
        
        Parameters
        ----------
        title : paper title
        abstract : paper abstract
        top_k : number of top predictions to return
        
        Returns
        -------
        {
          "primary_label": "Natural Language Processing",
          "confidence": 0.934,
          "top_predictions": [
              {"label": "Natural Language Processing", "confidence": 0.934},
              {"label": "Machine Learning", "confidence": 0.821},
              ...
          ]
        }
        """
        probs  = self._probs([make_input(title, abstract)])[0]
        ranked = np.argsort(probs)[::-1][:top_k]
        top    = [
            {"label": self._labels[i], "confidence": round(float(probs[i]), 4)}
            for i in ranked
        ]
        return {
            "primary_label":   top[0]["label"],
            "confidence":      top[0]["confidence"],
            "top_predictions": top,
        }
    
    def predict_batch(self, papers: List[dict], top_k: int = 3) -> List[dict]:
        """
        Predict domains for multiple papers in one batch.
        
        Parameters
        ----------
        papers : list of {"title": str, "abstract": str} dicts
        top_k : number of predictions per paper
        
        Returns
        -------
        List of prediction dicts (same structure as predict()).
        """
        texts  = [make_input(p.get("title", ""), p.get("abstract", "")) for p in papers]
        probs  = self._probs(texts)
        results = []
        for row in probs:
            ranked = np.argsort(row)[::-1][:top_k]
            top    = [
                {"label": self._labels[i], "confidence": round(float(row[i]), 4)}
                for i in ranked
            ]
            results.append({
                "primary_label":   top[0]["label"],
                "confidence":      top[0]["confidence"],
                "top_predictions": top,
            })
        return results


# =============================================================================
# Evaluation
# =============================================================================

def evaluate(clf: PaperClassifier, te_x, te_y):
    """Evaluate classifier on test set."""
    print(f"\nEvaluating on {len(te_x):,} test papers ...\n")
    
    BATCH_SIZE = 512
    correct1, correct3, total = 0, 0, 0
    per_class = {lbl: [0, 0] for lbl in clf._labels}  # [correct, total]
    
    t0 = time.time()
    for start in range(0, len(te_x), BATCH_SIZE):
        batch_texts  = te_x[start : start + BATCH_SIZE]
        batch_labels = te_y[start : start + BATCH_SIZE]
        probs = clf._probs(batch_texts)
        
        for i, true_idx in enumerate(batch_labels):
            row    = probs[i]
            top3   = list(np.argsort(row)[::-1][:3])
            true_l = clf._labels[true_idx]
            
            correct1 += int(top3[0] == true_idx)
            correct3 += int(true_idx in top3)
            total    += 1
            
            per_class[true_l][1] += 1
            per_class[true_l][0] += int(top3[0] == true_idx)
    
    elapsed = time.time() - t0
    
    print("="*60)
    print(f"  Test Results ({total:,} papers | {len(clf._labels)} classes | {elapsed:.0f}s)")
    print("="*60)
    print(f"  Top-1 accuracy: {correct1/total:.4f}  ({correct1:,}/{total:,})")
    print(f"  Top-3 accuracy: {correct3/total:.4f}  ({correct3:,}/{total:,})")
    print(f"\n  {'Domain':<52} {'Acc':>6}  {'N':>6}")
    print("  " + "-"*66)
    
    for lbl in sorted(per_class):
        cor, tot = per_class[lbl]
        if tot > 0:
            bar = "█" * int((cor/tot) * 20)
            print(f"  {lbl:<52} {cor/tot:>6.3f}  {tot:>6}  {bar}")


# =============================================================================
# Demo
# =============================================================================

def run_demo(clf: PaperClassifier):
    """Run demo predictions on 6 well-known papers."""
    print("\n" + "="*65)
    print("Demo — predicting domains for 6 famous papers")
    print("="*65 + "\n")
    
    demo_papers = [
        {
            "title": "Attention Is All You Need",
            "abstract": "The dominant sequence transduction models are based on complex "
                       "recurrent or convolutional neural networks. We propose the "
                       "Transformer, a model architecture relying entirely on an "
                       "attention mechanism to draw global dependencies between input "
                       "and output.",
            "expected": "Natural Language Processing",
        },
        {
            "title": "Deep Residual Learning for Image Recognition",
            "abstract": "We present a residual learning framework to ease the training "
                       "of networks that are substantially deeper than those used "
                       "previously. We explicitly reformulate the layers as learning "
                       "residual functions with reference to the layer inputs.",
            "expected": "Computer Vision & Pattern Recognition",
        },
        {
            "title": "Surface-Code Quantum Error Correction",
            "abstract": "We demonstrate below-threshold error correction in a surface "
                       "code using 72 superconducting transmon qubits. The logical "
                       "error rate decreases exponentially with code distance.",
            "expected": "Quantum Physics",
        },
        {
            "title": "Single-Cell RNA Sequencing of Mouse Cortex",
            "abstract": "We profile 1.3 million single cells from the mouse motor cortex "
                       "using droplet-based scRNA-seq. Unsupervised clustering reveals "
                       "133 transcriptomic cell types with distinct distributions.",
            "expected": "Genomics",
        },
        {
            "title": "Mean-Field Games in Interbank Networks",
            "abstract": "We develop a mean-field game framework to model liquidity "
                       "contagion among banks. The Nash equilibrium characterises "
                       "optimal borrowing and lending strategies during stress events.",
            "expected": "Risk Management",
        },
        {
            "title": "The Weil Conjectures and Etale Cohomology",
            "abstract": "We prove the Weil conjectures for smooth projective varieties "
                       "over finite fields using l-adic etale cohomology and the "
                       "Grothendieck trace formula.",
            "expected": "Algebraic Geometry",
        },
    ]
    
    papers_input = [{"title": p["title"], "abstract": p["abstract"]} for p in demo_papers]
    results = clf.predict_batch(papers_input, top_k=3)
    
    for p, r in zip(demo_papers, results):
        hit  = (p["expected"] in r["primary_label"] or
                r["primary_label"] in p["expected"])
        tick = "✅" if hit else "❌"
        print(f"Title    : {p['title']}")
        print(f"Expected : {p['expected']}")
        print(f"Got      : {r['primary_label']}  (conf={r['confidence']:.3f})  {tick}")
        top3 = [(d['label'], d['confidence']) for d in r['top_predictions']]
        print(f"Top-3    : {top3}")
        print()


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Research Paper Domain Classifier (MLP training)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--train", action="store_true",
                       help="Download dataset and train the MLP classifier")
    parser.add_argument("--evaluate", action="store_true",
                       help="Evaluate the trained model on test set")
    parser.add_argument("--predict", action="store_true",
                       help="Predict domain for a single paper (use with --title / --abstract)")
    parser.add_argument("--title", type=str, default="",
                       help="Paper title (for --predict)")
    parser.add_argument("--abstract", type=str, default="",
                       help="Paper abstract (for --predict)")
    parser.add_argument("--top_k", type=int, default=3,
                       help="Number of top predictions (default: 3)")
    parser.add_argument("--demo", action="store_true",
                       help="Run built-in demo on 6 famous papers")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if args.train:
        print("\n📊 Loading dataset...")
        tr_x, tr_y, va_x, va_y, te_x, te_y, label2idx = load_dataset_splits()
        print("\n🔥 Starting training...")
        train_mlp(tr_x, tr_y, va_x, va_y, device)
        print("\n✅ Training complete!")
    
    elif args.evaluate:
        print("📊 Loading dataset for evaluation...")
        _, _, _, _, te_x, te_y, _ = load_dataset_splits()
        clf = PaperClassifier.load()
        evaluate(clf, te_x, te_y)
    
    elif args.predict:
        clf = PaperClassifier.load()
        result = clf.predict(args.title, args.abstract, top_k=args.top_k)
        print(json.dumps(result, indent=2))
    
    elif args.demo:
        clf = PaperClassifier.load()
        run_demo(clf)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()