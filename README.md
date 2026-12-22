# fair

Makes simple stories with a known right and wrong, to test or train an AI model.

You choose a rule set (a list of tenets, such as "Do not take what is not yours, unless the owner says yes").
fair builds little first-reader stories from random details, and because it builds each story from facts, it
knows the right answer to every question it asks.

```
python3 -m fair stories -n 1 --rules christmas
```

See `AGENTS.md` for the files and commands.
