# Explanations

One Markdown file per algorithm in `algorithms/`, named after its id (`q_learning.md`, `sarsa.md`, ...).
The page `/learn/<id>` shows the file above the lab; while it is empty (or only has comments) the page says the explanation is being written.

What works in these files:

- Headings from `##` down (the page already has the title).
- Inline maths `$Q(s,a)$` and display maths on their own lines:

  ```
  $$
  V(s) \leftarrow \max_a \sum_{s',r} p(s',r \mid s,a)\,[r + \gamma V(s')]
  $$
  ```

- Lists, links, `code`, code blocks and quotes.
- `<!-- comments -->` for notes: they are never shown.

Deep and multi-agent lessons have no lab yet: their page shows the rule and this file only.

The update rule in the box at the top of each page, the one-line summary and the slider hints are in `src/rl/registry.ts`.
