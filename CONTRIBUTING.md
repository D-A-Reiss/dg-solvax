# Contributing

Thanks for your interest in contributing to `dg-solvax`! Bug reports, bug fixes, documentation improvements, and new features (including benchmarks and example problems) are all welcome.


## Development setup

Clone the repository and install the development dependencies with [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run pre-commit install
```

This installs a pre-commit hook that runs formatting, linting, the unit tests, and secret scanning on every commit. The secret scanning hook requires the `gitleaks`, e.g. installed via Homebrew:

```sh
brew install gitleaks
```

To run all checks on demand, use:
```sh
uv run pre-commit run --all-files
```


## Making changes

- Format and lint: `uv run --group lint ruff format .` and `uv run --group lint ruff check --fix .`.
- Unit tests: `uv run pytest`. 
- Benchmarks: `uv run pytest benchmarks`.
- Examples (need plotly from the `utils` group): `uv run --group utils python -m examples.linear_advection_eq`.
- Docs preview: `uv run --group docs mkdocs serve`.

Please add or adjust unit tests for any changed public behavior. Bug fixes should come with a test that fails without the fix.


## Submitting changes

Open a pull request against `main` with a short description of the change and how you verified it. CI must pass; it runs formatting and linting, the unit tests on all supported Python versions, the package build, and secret scanning.


## Releasing

Releases are cut from `main` by the repository owner. The `Release` workflow runs in two phases: a dispatch that prepares the release and opens a pull request, and the merge of that pull request, which tags the release, publishes to PyPI, and publishes the GitHub release.

### 1. Prepare the release

Start the `Release` workflow from the `main` branch (Actions → Release → Run workflow) with:

- `bump`: `patch`, `minor`, or `major`. This starts a new release and computes the next version from the current one.
- `notes`: release notes in Markdown.

The run checks out `main`, runs CI and the docs build, bumps the version with `uv version --bump`, builds the distributions, and opens a pull request from `release/v<version>` to `main` titled `release v<version>`, using the notes as its body. A successful run only means the pull request exists; nothing is tagged or published yet.

Review the pull request before merging. Its body is reused verbatim as the release notes, so edit it there if the wording needs to change. Do not merge it with an empty body, because the finalize step rejects empty notes.

### 2. Finalize the release

Approve and squash-merge the release pull request. The branch holds a single commit, so squashing keeps `main` linear. Closing the pull request without merging abandons the release and leaves `main` untouched. A merge runs the same workflow again (via `pull_request: closed`), which:

1. takes the tag from the pull request title and the notes from its body,
2. verifies that the version on `main` matches the tag,
3. tags the merge commit, creates a draft GitHub release, and attaches the built distributions,
4. publishes to PyPI using trusted publishing, and
5. makes the draft release public.

A release therefore needs two approvals: the pull request review required by branch protection (the pull request is opened by `github-actions[bot]`, so the owner can approve it), and the `pypi` deployment, whose environment requires a reviewer. The `publish` job waits for the deployment approval, so approve it from the run view. The publish step is skipped when the version already exists on PyPI, so a retry cannot upload the same version twice.

### Retrying a failed finalize

If tagging, publishing, or finalizing fails, `main` already carries the bumped version. Do not dispatch a new release with `bump`, because that would compute the *next* version. Instead run `Release` from `main` with:

- `tag`: the tag to finalize, e.g. `v1.2.3`.
- `notes`: the release notes (must not be empty).

That path skips CI and the version bump and re-runs the verification, tag, publish, and finalize steps without a new pull request. The rollback steps of a failed run delete the draft release and tag it created, so the retry starts clean.

Manual dispatches are restricted to the repository owner and to `main`, enforced by the `guard` job; any other actor or branch fails there. The merge path only reacts to merged pull requests titled `release v…` that were opened by `github-actions[bot]`, so ordinary pull requests never publish.
