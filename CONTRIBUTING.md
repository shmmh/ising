# Contributing

Thanks for helping out! A few rules keep the history clean.

## Workflow
1. Fork the repo and create a branch from `main` named `type/short-description`
   (e.g. `feat/dark-mode`, `fix/login-crash`).
2. Keep your branch up to date by **rebasing** on `main` (`git pull --rebase upstream main`),
   not by merging `main` into it.
3. Open a pull request against `main`. Small, focused PRs are reviewed fastest.

## Pull request titles
PRs are squash-merged, so the **PR title becomes the commit message** and must follow
[Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<optional scope>)!: <short summary>
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
Add `!` for breaking changes. A CI check validates the title.

Individual commits inside your PR can be anything; they are squashed on merge.

## Before opening a PR
- Make sure the project builds and tests pass.
- Describe what changed and why in the PR description.
