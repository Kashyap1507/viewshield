# ViewShield demo guide (Team 6)

**Online:** <https://viewshield.onrender.com> (anyone can open it; shows saved AI answers)
**Laptop, with live AI:** `bash start_demo.sh`, then <http://localhost:8501>

## Before you present

1. Open the online link **2 minutes early**. The free server sleeps after 15 minutes
   without visitors and needs about 50 seconds to wake up.
2. If you want live questions, run `bash start_demo.sh` on the laptop and keep the
   charger plugged in.

## What ViewShield does (say this first, 30 seconds)

> AI assistants can turn English questions into SQL. When a database is reorganised
> (tables split, renamed, merged), the AI sees an unfamiliar layout and starts getting
> answers wrong. ViewShield puts SQL views in front of the database that keep the
> original table names, so the AI keeps seeing the layout it knows.

We compare three approaches:

| Card | What the AI is shown |
|------|----------------------|
| 🔴 No protection (M0) | the changed tables as they are now |
| 🟡 Change note (M1) | the changed tables plus a short note about what changed |
| 🔵 ViewShield (M2) | our views, which look exactly like the original tables |

## Demo steps (5 minutes)

1. **Sidebar:** Database = *California Schools*, change = *A table split into two*.
2. **💬 Try a question:** pick *"What is the unabbreviated mailing street address of the
   school with the highest FRPM count for K-12 students?"* and click **Ask all three ▶**.
   The 🎯 Expected answer box shows the right result; 🔴 and 🟡 are **wrong**, 🔵
   ViewShield is **correct**. Open *SQL the AI wrote* in each card to show why.
3. **🔍 What changed:** read the change, open a view, click **Run the check ✔**:
   "No data lost".
4. **📊 Results:** the three score cards and the chart.
   - California Schools: ViewShield 40 % vs 25–30 % for the others.
   - Superheroes: ViewShield gives the same score (60 %) on every kind of change,
     so it is stable.
   - Speed: views add about **+2 %** time on SQLite and **+14 %** on DuckDB.
5. *(Optional, laptop only)* Choose **Live AI**, pick **✏️ Type my own question**, and
   ask the professor's question.

## Live questions (laptop)

- The question must be about the chosen database (California Schools or Superheroes).
- Values are case-sensitive. Put the exact spelling in **Hint for the AI**, for example
  question *How many superheroes have blue eyes?* with hint
  `blue eyes refers to colour = 'Blue'` (answer: 234).
- New questions have no answer key, so the cards say "Answer not checked". Compare the
  SQL: ViewShield uses the original table names.

## Likely questions

- **Why is ViewShield not always the most accurate?** On Superheroes the changes were
  easy, so the others also did well. ViewShield's strength is that its score does not
  change whatever change is made.
- **How do you know no data was lost?** Every original table is compared with its view
  in both directions with `EXCEPT`. All changes passed.
- **Why only saved answers online?** The AI model needs about 5 GB of memory; free
  hosting gives about 0.5 GB. The live AI runs on our laptop.

## If something goes wrong

| Problem | Fix |
|---------|-----|
| Website slow to open | It was asleep; wait about 1 minute |
| "Could not reach the AI model" | Run `brew services start ollama`, then ask again |
| `streamlit: command not found` | Use `bash start_demo.sh` instead |
| Live answer is 0 or empty | Add the exact value spelling in the Hint box |
