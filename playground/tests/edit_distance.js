EditDistance.distance("kitten", "sitting");

// %%
EditDistance.distance("sunday", "saturday");

// %%
EditDistance.distance("abc", "abc");

// %%
EditDistance.distance("", "hello");

// %%
EditDistance.alignWords("kitten", "sitting", {markSubstitutions: true});// add circumflex for substitutions

// %%
EditDistance.alignWords("sunday", "saturday", {markSubstitutions: true});

// %%
EditDistance.alignWords("cat", "bat", {markSubstitutions: true});
