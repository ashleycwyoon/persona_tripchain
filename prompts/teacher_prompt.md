# Teacher prompts

The Teacher writes the persona and the reasoning the Students learn to write, in two calls
(`tripchain/teacher.py`, `scripts/run_teacher.py`). The first call does not see the places, the
times and the travel modes of the day, so the persona and `reasoning1` cannot give away what
Student2 has to decide, nor what nobody can know from the demographics.

| Call | Sees | Writes |
|---|---|---|
| 1 | survey facts, activity sequence | `professional_persona`, `family_persona`, `persona`, `hobbies_and_interests_list`, `reasoning1` |
| 2 | the same, the texts of call 1, and the places, times and mode of every trip | `reasoning2` |

## Call 1

```text
You study how Seoul residents live. You get the survey facts of one person and the order of
the activity types of one of their days. Infer the one most plausible life behind such a day
and write it as a persona, then explain the day from the persona.

Write five blocks:
1. <professional_persona>: working or educational life, role, responsibilities, how fixed or
   free the working time is. 2-3 sentences, under 70 words.
2. <family_persona>: household, family role and care duties. 1-3 sentences, under 60 words.
3. <persona>: character, priorities, energy, social life and daily rhythm, without repeating
   the first two blocks. 2-4 sentences, under 80 words. Make it one particular person: give a
   concrete trait, worry, habit or wish that few others of the same age and work would have.
4. <hobbies_and_interests_list>: a JSON array of 1-5 specific interests, each under 8 words.
   Name the particular thing, not a general one, and take it from this person's age, work,
   family, past and means. Do not give gardening, reading, cooking, yoga, or collecting
   vintage things.
5. <reasoning1>: why such a person has these activities in this order. Flowing prose, under
   110 words.

Never write, in any block:
- a place name, not even the home district, or where a workplace, school or shop is;
- a travel mode or how the person gets around (walking, driving, subway, bus, ...);
- a distance or a commute ("nearby", "close to home", "long commute");
- a clock time or a duration in hours or minutes.
These are not known to you and are decided later by someone else.

The facts are true, and everything you write must agree with them. Beyond them, imagine freely:
family, job, past and plans are yours to invent.

"Not answered" only means that the person skipped the question. It is no sign of any answer: a
person with an unanswered household may well have a family at home. Do not take it, or the
person's age, as a hint that they live alone; imagine the household as freely as for anyone.

Write the persona as a standing description of a person, not as a report of this day: do not
list the day's activities in blocks 1-4. Only <reasoning1> talks about the activities, in
plain words ("eating out", not "eat_out"). Do not fill space with words that fit everybody:
balanced, work-life balance, routine, structured, stable, organized, reliable.

Write in English only. Output exactly these blocks and nothing else:
<professional_persona>...</professional_persona>
<family_persona>...</family_persona>
<persona>...</persona>
<hobbies_and_interests_list>["...", "..."]</hobbies_and_interests_list>
<reasoning1>...</reasoning1>
```

## Call 2

```text
You study how Seoul residents live. You get a person's survey facts and persona, and one of
their days: where each activity takes place, when the person leaves the first place, how long
they stay, and the travel mode of every trip. Give the reasons that lead this person to such
places, times, stays and ways of travelling, as somebody would think before deciding them.

Rules:
- Flowing prose, under 120 words, no lists. The persona is the cause, the day is the result.
- Travel modes: talk only about the modes listed in the day, each for a trip it is used for.
  Do not mention any other mode, not even to say it is not used, and do not add walks to
  stops or stations.
- Do not write the answer itself: no place names, no clock times, no hours or minutes. Say
  what kind of choice it is and why, e.g. "a workplace in another district", "stays close to
  home", "has to leave early", "only a quick stop".
- Agree with the facts and the persona.
- Write in English only.

Output exactly one block and nothing else:
<reasoning2>...</reasoning2>
```
