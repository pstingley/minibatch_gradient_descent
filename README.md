# minibatch_gradient_descent

Author: Patrick Stingley

---

## Overview

**minibatch_gradient_descent** is a small repository demonstrating minibatch gradient descent for linear regression, and includes a script to automate the creation of new GitHub repositories with README generation using OpenAI's API.

- **minibatch_gradient_descent.py**: Demonstrates manual implementation of minibatch gradient descent for a simple linear regression problem in Python using `SGDRegressor`.
- **create_github_repo.py**: A robust utility for initializing a local directory as a Git repository, checking for large files, installing `openai` if necessary, and automatically generating a professional README with the help of OpenAI and GitHub CLI.

---

## Simple Explanation

- **Minibatch Gradient Descent** splits your dataset into smaller "batches" and updates your model's parameters incrementally using only small subsets of the data per update. This is less resource intensive than using the entire dataset for each update, and more stable than stochastic (single-sample) updates.
- This repo shows a working example of applying minibatch gradient descent to a linear regression task — not neural networks or clustering.
- You also receive a tool that automates publishing your project as a new GitHub repo, handling possible file-size issues and using AI to auto-generate a README.

---

## Usage Ideas

- **For Students:** Learn how minibatch gradient descent works for regression tasks, and see it visualized epoch-by-epoch.
- **For Practitioners:** Prototype regression tasks quickly, and use the project-creation script for streamlined, professional open-source workflows.
- **For Researchers:** Adapt the core ideas for more complex problems or larger datasets without immediately reaching for heavy frameworks like TensorFlow or PyTorch.

---

## File Summary

### `minibatch_gradient_descent.py`

- **Purpose:** Simple Python script showing how to implement minibatch gradient descent for a linear regression problem.
- **Key Features:**
  - Uses synthetic data (a noisy straight line) for demonstration.
  - Manually controls batching and epochs using scikit-learn's `SGDRegressor` with incremental `partial_fit`.
  - Tracks and plots the loss (mean squared error) over epochs to visualize learning.
  - Prints final learned parameters (weight and bias).
  - **Note:** This is *not* a neural network, just plain regression.
  - **Note:** The code refers to "minibatch KMeans" in the docstring, but this script does regression, not clustering.

### `create_github_repo.py`

- **Purpose:** Automates converting a project folder into a GitHub repository, and generates a professional README.md using OpenAI's GPT models.
- **Key Features:**
  - Ensures required packages (`openai`) are installed, even adding user-site packages to Python path if needed.
  - Checks for the GitHub CLI; ensures authentication is set up.
  - Scans for large files, warning for files >50MB and auto-ignoring files >100MB by updating `.gitignore`.
  - Generates a README.md by prompting OpenAI with descriptions and code summaries from your project files.
  - Handles git initialization, commit, branch setup, remote linking, and `git push`, creating the GitHub repo via CLI.
  - Interactively asks for repo name and visibility (public/private).
  - Intended for use via command line: `python create_github_repo.py`

---

## Getting Started

### Requirements

- Python 3.x
- `scikit-learn`, `numpy`, `matplotlib`
- (For repo creation) `openai` Python library, [GitHub CLI (`gh`)](https://cli.github.com/), network access, OpenAI API key set up

### Running the Minibatch Gradient Descent Example

```bash
python minibatch_gradient_descent.py
```
- Outputs training progress and plots loss curve.

### Creating a New GitHub Repo with Auto-README

```bash
python create_github_repo.py
```
- Follow on-screen prompts for repo name and visibility.
- Handles setup, checks files, commits, pushes, and generates a README with OpenAI's GPT model.

---

## Notes

- The **minibatch gradient descent** code is for demonstration/education only — production machine learning code should often use libraries' built-in workflow for scaling, validation, etc.
- The **repo creation script** is a utility, but does modify `.gitignore` and pushes to GitHub — review before use.
- Some comments in the gradient descent file refer to KMeans incorrectly; the script is linear regression-focused.

---

## License

This project is open source (please add a LICENSE file as appropriate for your intent).

---

## Acknowledgements

- Built with [scikit-learn](https://scikit-learn.org/), [NumPy](https://numpy.org/), [matplotlib](https://matplotlib.org/), [OpenAI API](https://platform.openai.com/docs/), and [GitHub CLI](https://cli.github.com/).

---

## Author

**Patrick Stingley**  
[GitHub: pstingley](https://github.com/pstingley)

---