List.of(1, 2, 3, 4, 5).filter(x => x % 2 === 0).map(x => x * 10);

// %%
// a playlist: these operations return new lists
const rock = List.of("Creep", "Zombie", "Africa");
const pop = List.of("Dreams", "Believer");
const party = rock.union(pop);
["party: " + party, "sorted: " + party.sort((a, b) => a.localeCompare(b)), "reversed: " + party.reverse(), "rock: " + rock].join("\n");

// %%
// flatMap: one list per element, all joined
List.of("to be", "or not", "to be").flatMap(line => List.fromArray(line.split(" ")));

// %%
// every card of a small deck
const ranks = List.of("A", "K", "Q");
const suits = List.of("♠", "♥");
ranks.flatMap(rank => suits.map(suit => rank + suit));

// %%
// prod: the same pairs without writing the two loops
ranks.prod(suits);
