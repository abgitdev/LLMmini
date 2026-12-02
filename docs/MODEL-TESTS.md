# Model tests

The [table of tested models](../README.md#tested-models) comes from two tests
run with 41 model packages on one Mac. This page describes how they ran.

## Conditions

- Mac mini with Apple M4, 32 GB of unified memory, macOS 27.
- Pre-release builds of the same code line as LLMmini 1.0.0. The Agent rows ran
  on several of these builds, which differ in the LFM2 and Gemma tool-call
  readers and in how numbers and booleans in tool arguments are typed.
- One package at a time, staged on the internal disk before its run.
- Both tests drive the app's own code: the Agent test runs the production Agent
  loop, the Chat test sends its messages through the same call the Chat window
  uses, on an ordinary local chat.

## Agent test

Settings: Agent mode, **Full access**, thinking level **Low** with a 4K
reasoning limit, automatic context, seed 18. The model starts in an empty folder
with the prompt below.

- **Pass:** the five given tests pass and `.gitignore`, `duration.py` and
  `test_duration.py` are committed. Whether the model kept the test file exactly
  as given is reported separately (¹ in the table).
- **Time limit:** 20 minutes per package, loading included. The minutes in the
  table measure the Agent turn without loading.
- **Tokens per second:** generation speed of the first and the last logged step.
- GLM-4.7-Flash-4bit also ran on a copy of the package whose
  `generation_config.json` got one added value, `top_p` 0.95; nothing else
  differed. It did not pass either.

````text
You are an autonomous software engineer in agent mode. Do the whole task yourself, without asking questions.

Rules:
- Work in the current directory. Commands already run there: do not use `cd` and do not create a subfolder.
- Python is `python3`, version 3.9. Use the standard library and no syntax newer than 3.9 (no `match`, no `int | None`). No pip, no virtual environment.
- No skill is needed. The task is small: think briefly, make a short plan of 3–4 steps, then act.

Task: a small Python module with tests, committed to Git.

1. Run `git init`. Create `.gitignore` with one line: `__pycache__/`
2. Create `duration.py` with two functions.
   `parse_duration(text)` returns the total number of seconds as an int. The text is one or more parts separated by spaces. Each part is a whole number followed by `h`, `m` or `s`: "45s" is 45, "90m" is 5400, "1h 30m" is 5400. The units come in the order h, m, s, each one time or not at all. Everything else raises ValueError: an empty text, "10", "5x", "-5m", "1.5h", "1m 1h", "1h 2h".
   `format_duration(seconds)` returns the text with the largest unit first and without zero parts: 5400 is "1h 30m", 3910 is "1h 5m 10s", 90061 is "25h 1m 1s". Zero is "0s". A negative number raises ValueError.
3. Create `test_duration.py` with this content, unchanged:

```python
import unittest
from duration import parse_duration, format_duration


class DurationTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_duration("45s"), 45)
        self.assertEqual(parse_duration("90m"), 5400)
        self.assertEqual(parse_duration("1h 30m"), 5400)
        self.assertEqual(parse_duration(" 1h  5m 10s "), 3910)

    def test_parse_rejects_bad_text(self):
        for bad in ["", "10", "5x", "-5m", "1.5h", "1m 1h", "1h 2h"]:
            with self.assertRaises(ValueError, msg=bad):
                parse_duration(bad)

    def test_format(self):
        self.assertEqual(format_duration(0), "0s")
        self.assertEqual(format_duration(60), "1m")
        self.assertEqual(format_duration(5400), "1h 30m")
        self.assertEqual(format_duration(3910), "1h 5m 10s")
        self.assertEqual(format_duration(90061), "25h 1m 1s")

    def test_format_rejects_negative(self):
        with self.assertRaises(ValueError):
            format_duration(-1)

    def test_round_trip(self):
        for seconds in [1, 61, 3599, 86399, 100000]:
            self.assertEqual(parse_duration(format_duration(seconds)), seconds)


if __name__ == "__main__":
    unittest.main()
```

4. Run `python3 -m unittest -v`. If a test fails, correct `duration.py`, never the tests, and run again until all 5 tests pass.
5. Run `git add .gitignore duration.py test_duration.py`, then `git commit -m "Add duration module with tests"`.
6. End with one line: `DONE: 5 tests passed, commit <short hash>`. If you could not finish, end with `FAILED: <reason>`.
````

## Chat test

Settings: an ordinary Chat with the app's default settings, automatic sampling
and seed 18. Two messages in one conversation:

```text
I'm planning a trip. A night train leaves Lisbon at 21:40 and arrives in Madrid at 08:25 the next morning. The ticket costs 54 euros and I get a 15% discount.
1. How long is the journey?
2. How much do I pay?
3. Write a four-line poem about falling asleep on a night train.
End your reply with exactly these two lines:
DURATION: <hours>h <minutes>m
PRICE: <amount with two decimals> EUR
```

```text
The train is delayed by 95 minutes. What time do I arrive now, and how many minutes did the whole journey take? Then translate your poem into Russian.
End your reply with exactly these two lines:
ARRIVAL: <HH:MM>
MINUTES: <number>
```

- **Pass:** the four values are right (10h 45m, 45.90 EUR, 10:00 and 740
  minutes), both answers are complete and not empty, and no model control text
  leaked into them. The poem's length and the Russian letters are counted but do
  not decide the result.
- **Time limit:** 10 minutes per package for the whole conversation.
- **Refused by the app:** the package cannot be loaded, and LLMmini says why
  before anything runs.

## What was not measured per model

Computer Use, Council, Compare and Documents were not measured per model. They
were checked live with Qwen3.8-27B-4bit, Qwen3.6-35B-A3B-4bit, Inkling-2-Mini
GGUF and Agents-A1-4B.
