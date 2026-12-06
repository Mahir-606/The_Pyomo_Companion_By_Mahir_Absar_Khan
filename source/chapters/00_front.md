id: preface
kind: front
title: Preface
---
I wrote this book for the moment every optimization researcher knows well. You have a model on paper, a deadline in your calendar, and a blinking cursor in an empty Python file. You remember roughly what a `Constraint` is, but not whether the rule receives the model first or the index first, how to read a dual value back, or why the solver just said *infeasible*.

Pyomo is a superb tool for that moment. It lets you write optimization models in Python almost exactly as you write them on paper, then hand them to dozens of solvers without rewriting a line. Its documentation is thorough but scattered across reference pages, and most tutorials stop at the first linear program. Between "hello world" and the models in research papers lies a gap of syntax, idioms and modeling tricks that is usually learned slowly, by trial and error.

This book is meant to close that gap and then stay on your desk. It has three jobs:

1. **Teach the ideas.** Part I explains optimization in plain language: what variables, constraints, relaxations, duals and solvers are, and how the pieces fit together.
2. **Explain the language.** Part II is a reference to Pyomo's syntax. Every component gets its signature, a plain-English meaning, its arguments, a short tested example, and the mistakes people commonly make with it.
3. **Show it working.** Parts III–VI contain forty complete programs: ten easy, ten medium, ten hard, and ten modeled on recent research papers. Every line of code has its explanation printed right beside it. Every program was executed for this book, and the outputs you see are the real outputs.

The research examples deserve a special word. They come from papers in machine learning and optimization (*JMLR*, *Operations Research*, *Mathematical Programming Computation*, NeurIPS), process systems engineering and energy systems. Each one states the problem the paper addresses, then rebuilds the core model and its data-analysis pipeline in compact, readable Pyomo. They are not the authors' original code. They are faithful, simplified re-implementations on synthetic data, written so you can see *how* Pyomo is used in research and adapt the pattern to your own work.

Use this book however you like. Read it front to back, or keep it open beside your editor and jump straight to the page you need. The table of contents, the syntax index at the back and the search box are there for exactly that.

Optimization is one of the most useful ideas in engineering and science: say precisely what you want, say precisely what is allowed, and let mathematics find the best answer. I hope this book makes that idea a little easier to put to work.

<p class="sig">Mahir Absar Khan<br>November 2026</p>

===
id: acknowledgments
kind: front
title: Acknowledgments
---
This book stands on the work of many people.

First, the developers and maintainers of **Pyomo**, who have built and freely shared one of the most capable optimization modeling environments available. The same gratitude goes to the teams behind the open-source solvers used throughout the book: **HiGHS**, **Ipopt**, **CBC**, **Bonmin** and **Couenne**. The examples would be impossible without the research software that extends Pyomo, especially **mpi-sppy**, **parmest**, **Pyomo.GDP** and **pyomo.dae**, and without the scientific Python ecosystem (NumPy, pandas, scikit-learn, Matplotlib).

I thank the authors of the research papers revisited in Part VI. Their published methods and openly released software made it possible to rebuild their core models as teaching examples. Any simplification or error in those re-implementations is mine.

I am grateful to my colleagues at the Computational Intelligence and Operations Laboratory for many conversations about models that refused to solve, and to my teachers, who taught me to ask what a model is really saying.

Finally, thank you, the reader, for choosing to learn something difficult and useful.

===
id: how-to-use
kind: front
title: How to Use This Book
---
## Who this book is for
Students, researchers and engineers who know basic Python (variables, lists, dictionaries, loops, functions) and want to build optimization models with Pyomo, whether for an assignment, a thesis or a research paper. No prior optimization course is assumed: Part I builds the vocabulary from scratch.

## How the book is organized

| Part | What it gives you | Read it when |
|---|---|---|
| **I. Foundations** | Optimization concepts, installation, the anatomy of a model | You are new to optimization or to Pyomo |
| **II. The Pyomo Language** | A reference entry for every important component and function | You forget syntax, or want to know every option |
| **III. Easy Examples** | Ten small, complete models, one new idea each | You want to see the basics in action |
| **IV. Medium Examples** | Ten realistic models with data handling and modeling tricks | You are building assignment-sized models |
| **V. Hard Examples** | Ten advanced models: routing, scheduling, stochastic, DAE, decomposition | You are building thesis-sized models |
| **VI. Research Examples** | Ten re-implementations of models from recent papers | You want to see how Pyomo is used in research |
| **Appendices** | Cheat sheet, complete syntax reference list, error-message guide, solver guide, glossary, index | You are stuck and need an answer fast |

## Three reading paths

- **"I am new to all of this."** Chapters 1–3, then the easy examples in order, dipping into Part II whenever an example uses something new.
- **"I know optimization, I need Pyomo."** Chapter 3, skim Part II, then the medium and hard examples.
- **"I am stuck right now."** Use the search box at the top of every page, the **Syntax Index** or **Appendix B: Complete Syntax Reference List** and **Appendix C: Error Messages and Fixes**.

## How to read an annotated example
Every example follows the same layout so you always know where to look:

1. **Problem**: the full question, as it would appear in an assignment.
2. **Mathematical model**: the formulation on paper.
3. **Code**: the complete program. Each line of code sits on the left and its explanation on the right (on a phone, the explanation appears directly under the line). The **Copy code** button copies clean code without explanations, ready to paste into your editor.
4. **Output**: the real output from running the program for this book.
5. **Understanding the result**: what the numbers mean and which modeling lesson to take away.
6. **Try it yourself**: small changes to practise with.

## Conventions

- Pyomo is always imported as `import pyomo.environ as pyo`, so every Pyomo name appears as `pyo.Name`. This makes clear what comes from Pyomo and what is plain Python.
- `code` in running text means something you would type.
- Boxes highlight three kinds of information:

!!! tip "Tip"
    A shortcut, a good habit, or a cleaner way to write something.

!!! warning "Common mistake"
    An error many people make, and how to avoid it.

!!! research "Research note"
    How the idea is used, reported or extended in research work.

## Software used
All code was run with **Python 3.13** and **Pyomo 6.11**, using these solvers: **HiGHS** (linear and mixed-integer), **Ipopt** (nonlinear), **CBC**, **Bonmin** and **Couenne** (mixed-integer nonlinear and global). Chapter 2 shows how to install them. Everything is free and open-source.
