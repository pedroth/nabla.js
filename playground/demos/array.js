NArray.of(1, 2, 3).zip(NArray.of("a", "b", "c"));

// %%
// a class gradebook
const grades = NArray.of(
    { name: "Teresa", course: "math", grade: 17 },
    { name: "Francis", course: "art", grade: 12 },
    { name: "Clare", course: "math", grade: 9 },
    { name: "Augustine", course: "art", grade: 19 },
    { name: "Cecilia", course: "math", grade: 14 }
);
const average = rows => rows.fold(0, (total, row) => total + row.grade) / rows.size();
grades.groupBy(row => row.course)
    .getEntries()
    .map(entry => entry.left() + ": average " + average(entry.right()).toFixed(1))
    .join("\n");

// %%
// who passed, best first
grades.filter(row => row.grade >= 10)
    .sort((a, b) => b.grade - a.grade)
    .map(row => row.name + " " + row.grade);

// %%
// prod: every pair of the two arrays
NArray.of("S", "M", "L").prod(NArray.of("red", "blue"));
