"""Creates a tiny synthetic SQuAD-format file so the pipeline can be tested without internet."""
import json, random
random.seed(0)
syll = ["ka","lo","mi","ru","ta","ve","zo","na","pe","shi","dor","bel"]
name = lambda: "".join(random.choice(syll) for _ in range(3)).capitalize()
paras = []
for _ in range(80):
    city, river, king, year = name(), name(), name(), random.randint(1200, 1900)
    ctx = (f"The city of {city} lies on the banks of the river {river}. It was founded in {year} by King {king}. "
           f"Merchants from distant lands traded spices and cloth there. The harbour of {city} grew quickly.")
    qas = [dict(id=f"{city}-1", question=f"In which year was the city of {city} founded?", answers=[dict(text=str(year), answer_start=0)]),
           dict(id=f"{city}-2", question=f"Which river runs beside {city}?", answers=[dict(text=river, answer_start=0)]),
           dict(id=f"{city}-3", question=f"Who founded {city}?", answers=[dict(text=f"King {king}", answer_start=0)])]
    paras.append(dict(context=ctx, qas=qas))
json.dump({"data": [{"title": "synthetic", "paragraphs": paras}]}, open("tests/smoke_squad.json", "w"))
print("wrote tests/smoke_squad.json with", len(paras), "paragraphs")
