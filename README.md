# Python Task 3 — Random Password Generator (Advanced Tier)

## Objective
A GUI tool that generates strong, cryptographically secure passwords based
on user-defined length and character-type criteria.

## Tech Stack
- Python 3, `tkinter` (GUI)
- `secrets` (cryptographically secure random generation)
- `pyperclip` (clipboard integration)

## Features Implemented
- [x] GUI with a spinbox for length and checkboxes for character types
- [x] Uses `secrets` module (not `random`) for secure generation
- [x] Password strength indicator (Weak / Medium / Strong) based on length
      and character diversity
- [x] Guaranteed at least one character from each selected type
- [x] "Copy to Clipboard" button using `pyperclip` — also auto-copies on generation
- [x] Option to exclude ambiguous characters (`0`, `O`, `l`, `1`, `I`)
- [x] Session-only history of the last 5 generated passwords (not saved to disk)
- [x] Input validation — minimum length 8, at least 2 character types required

## How to Run
```bash
pip install -r requirements.txt
python password_generator.py
```
1. Set the desired length and tick the character types to include.
2. Click **Generate Password** — the password is generated, shown, and
   automatically copied to your clipboard.
3. Use **Copy to Clipboard** any time to re-copy the currently shown password.

## Security Notes
- The `secrets` module is used instead of `random` because it is designed
  for cryptographic use cases such as password and token generation.
- The password history list lives only in memory for the current session
  and is cleared when the app closes — it is never written to disk.

## Self-Sourcing References
- Python documentation: `secrets` module (docs.python.org/3/library/secrets.html)
- "Python tkinter password generator GUI" (YouTube)
- "pyperclip Python tutorial"
