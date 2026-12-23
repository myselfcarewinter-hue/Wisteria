"""
Write src/lessons.inc: a checked worked example for common interview topics.

    python tools/make_lessons.py

A small model often picks the wrong example or gets the arithmetic wrong. So the numbers
do not come from the model: here the real algorithm runs and writes down every step, and
its answer is compared with a slow, obvious method.
"""

from collections import deque
from itertools import combinations
from pathlib import Path

LESSONS = []
# Same technique, new numbers. No answers here: the model would give them away.
EXERCISE = {
    "variable-size sliding window": "Find the minimum length of a contiguous subarray of [1, 4, 4, 2, 7] whose sum is at least 9. Write down left, right and the sum at every step.",
    "fixed-size sliding window": "Find the maximum sum of 4 neighbours in [4, 2, 1, 7, 8, 1, 2] without adding up any window from the beginning again.",
    "binary search": "Search for 4 in [1, 3, 5, 7, 9]. It is not there: at which values of low and high does the loop stop, and what do you return?",
    "two pointers": "Find two numbers in the sorted array [1, 3, 5, 8, 11] that add up to 13. Write down both pointers at every step.",
    "Kadane's algorithm": "Every number in [-3, -1, -2] is negative. What must the answer be, and what goes wrong if you start with best = 0?",
    "prefix sums": "Count the subarrays of [1, 1, 1] whose sum is exactly 2. Write down the hash map after every element.",
    "hash map lookup (two sum)": "Find two numbers in [3, 3, 4] that add up to 6. Why does it matter that you look before you store?",
    "reversing a linked list": "Reverse 1 -> 2 -> 3 -> 4 -> null on paper, then write the function again without looking.",
    "cycle detection in a linked list": "Change the function so that it returns the node where the cycle begins.",
    "stacks (matching brackets)": "What does the stack look like after each character of ([)], and at which character do you know the answer?",
    "merge sort": "Merge [1, 4, 6] and [2, 3, 7] by hand. How many comparisons did you need?",
    "breadth-first search": "Change the function so that it returns the shortest path from A to E, not only its length.",
    "dynamic programming (coin change)": "Coins [2, 5], amount 3. Fill in dp[0] to dp[3]. How do you show that an amount cannot be made?",
}
# Words that make it a different problem. No example is better than the wrong one.
NOT = {
    "variable-size sliding window": "fixed|maximum|substring|character|string|anagram",
    "fixed-size sliding window": "variable|dynamic|substring|character|string|anagram",
    "binary search": "tree|bst|rotated|2d|matrix|answer|bound|occurrence",
    "two pointers": "three|3|palindrome|container|linked|fast",
    "Kadane's algorithm": "product|circular|2d|length|minimum",
    "prefix sums": "2d|product|matrix|tree",
    "hash map lookup (two sum)": "tree|bst|sorted",
    "reversing a linked list": "group|doubly|recurs|between",
    "cycle detection in a linked list": "directed|graph|remove|start|middle",
    "stacks (matching brackets)": "queue|heap|overflow|full stack|full-stack|monotonic|min stack|memory|frame|call stack|longest|generate|implement",
    "merge sort": "quick|linked|inversion|vs",
    "breadth-first search": "dfs|depth|tree|matrix|grid|island|maze|dijkstra",
    "dynamic programming (coin change)": "knapsack|subsequence|fibonacci|stair|path|edit distance|matrix|robber|substring|ways",
}


def lesson(name: str, keywords: str, problem: str, steps: list[str], idea: str) -> None:
    LESSONS.append((name, keywords, problem, steps, idea))


def variable_window(a=(2, 3, 1, 2, 4, 3), target=7):
    steps, left, total, best = [], 0, 0, None
    for right, x in enumerate(a):
        total += x
        steps.append(f"right = {right}: add {x}. Window {list(a[left:right + 1])}, sum {total}."
                     + ("" if total >= target else f" Below {target}, so expand."))
        while total >= target:
            size = right - left + 1
            best = size if best is None else min(best, size)
            total -= a[left]
            left += 1
            steps.append(f"The sum was at least {target}, so record length {size} (best {best}) and shrink: remove {a[left - 1]}. "
                         f"left = {left}, window {list(a[left:right + 1])}, sum {total}.")
    assert best == min(j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) >= target)
    lesson("variable-size sliding window", "variable-size sliding|variable size sliding|variable sliding|dynamic sliding|sliding window",
           f"Find the minimum length of a contiguous subarray of {list(a)} whose sum is at least {target}. The window size is NOT given.",
           steps + [f"Answer: {best}."],
           "Expand with right until the window is valid; while it is valid, record the answer and shrink with left. "
           "Each pointer only moves forward, so the time is O(n) and the space O(1). It needs numbers that are not negative.")


def fixed_window(a=(2, 1, 5, 1, 3, 2), k=3):
    total = best = sum(a[:k])
    steps = [f"First window {list(a[:k])}: sum {total}, best {best}."]
    for r in range(k, len(a)):
        total += a[r] - a[r - k]
        best = max(best, total)
        steps.append(f"Add {a[r]}, remove {a[r - k]}: window {list(a[r - k + 1:r + 1])}, sum {total}, best {best}.")
    assert best == max(sum(a[i:i + k]) for i in range(len(a) - k + 1))
    lesson("fixed-size sliding window", "fixed-size sliding|fixed size sliding|fixed sliding|fixed window",
           f"Find the maximum sum of {k} neighbours in {list(a)}. The window size is given: k = {k}.", steps + [f"Answer: {best}."],
           "Do not add up each window again: add the element that enters and subtract the one that leaves. O(n) time, O(1) space.")


def binary_search(a=(1, 3, 5, 7, 9, 11, 13), target=11):
    steps, lo, hi = [], 0, len(a) - 1
    while True:
        mid = lo + (hi - lo) // 2
        s = f"low = {lo}, high = {hi}, mid = {mid}, value {a[mid]}: "
        if a[mid] == target:
            steps.append(s + f"found {target}. Answer: index {mid}.")
            break
        if a[mid] < target:
            lo = mid + 1
            steps.append(s + f"smaller than {target}, so low = {lo}.")
        else:
            hi = mid - 1
            steps.append(s + f"larger than {target}, so high = {hi}.")
    assert a.index(target) == mid
    lesson("binary search", "binary search|binary-search", f"Find {target} in the sorted array {list(a)}.", steps,
           "The array must be sorted. Each comparison throws away half of what is left: O(log n) time, O(1) space. "
           "mid = low + (high - low) / 2 avoids overflow, and the loop runs while low <= high.")


def two_pointers(a=(1, 2, 4, 6, 10), target=8):
    steps, i, j = [], 0, len(a) - 1
    while a[i] + a[j] != target:
        s = f"left = {i} ({a[i]}), right = {j} ({a[j]}): sum {a[i] + a[j]}, "
        if a[i] + a[j] < target:
            steps.append(s + "too small, so move left forward.")
            i += 1
        else:
            steps.append(s + "too large, so move right back.")
            j -= 1
    steps.append(f"left = {i} ({a[i]}), right = {j} ({a[j]}): sum {target}. Answer: indices {i} and {j}.")
    assert (i, j) in [(x, y) for x, y in combinations(range(len(a)), 2) if a[x] + a[y] == target]
    lesson("two pointers", "two pointer|two-pointer", f"Find two numbers in the sorted array {list(a)} that add up to {target}.", steps,
           "Because the array is sorted, a sum that is too small can only grow by moving left, and one that is too large can only "
           "fall by moving right. O(n) time, O(1) space.")


def kadane(a=(-2, 1, -3, 4, -1, 2, 1, -5, 4)):
    cur = best = a[0]
    steps = [f"Start: current {cur}, best {best}."]
    for x in a[1:]:
        old, cur = cur, max(x, cur + x)
        best = max(best, cur)
        steps.append(f"x = {x}: max({x}, {old} + ({x})) = {cur}. Best {best}.")
    assert best == max(sum(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))
    lesson("Kadane's algorithm", "kadane|maximum subarray|max subarray|largest sum subarray", f"Find the largest sum of a contiguous subarray of {list(a)}.",
           steps + [f"Answer: {best}."], "At each element, either extend the old subarray or start again here, whichever is larger. O(n) time, O(1) space.")


def prefix_sum(a=(1, 2, 3, -3, 4), k=3):
    count, total, seen, steps = 0, 0, {0: 1}, ["Start: prefix sum 0 was seen once."]
    for x in a:
        total += x
        hit = seen.get(total - k, 0)
        count += hit
        seen[total] = seen.get(total, 0) + 1
        steps.append(f"x = {x}: prefix {total}. {total} - {k} = {total - k} was seen {hit} time(s). Count {count}.")
    assert count == sum(sum(a[i:j]) == k for i in range(len(a)) for j in range(i + 1, len(a) + 1))
    lesson("prefix sums", "prefix sum|prefix-sum|subarray sum equals", f"Count the subarrays of {list(a)} whose sum is exactly {k}.", steps + [f"Answer: {count}."],
           "The sum of a subarray is the difference of two prefix sums, so look up prefix - k in a hash map of prefixes seen so far. "
           "O(n) time, O(n) space, and negative numbers are allowed.")


def two_sum(a=(2, 7, 11, 15, 4), target=15):
    seen, steps = {}, []
    for i, x in enumerate(a):
        if target - x in seen:
            j = seen[target - x]
            steps.append(f"i = {i}, x = {x}: need {target - x}, which is in the map at index {j}. Answer: indices {j} and {i}.")
            break
        steps.append(f"i = {i}, x = {x}: need {target - x}, not in the map. Store {x} -> {i}.")
        seen[x] = i
    assert a[i] + a[j] == target and i != j
    lesson("hash map lookup (two sum)", "two sum|two-sum", f"Find two numbers in {list(a)} that add up to {target}. The array is not sorted.", steps,
           "Remember what you have seen, so the partner is found in O(1) on average. O(n) time, O(n) space. Look before you store, "
           "so an element is never paired with itself.")


def reverse_list(a=(1, 2, 3)):
    show = lambda x: " -> ".join(map(str, x)) + " -> null" if x else "null"
    done, rest, steps = [], list(a), [f"Start: prev = null, cur = {show(list(a))}."]
    while rest:
        x = rest.pop(0)
        done.insert(0, x)
        steps.append(f"Save next = {show(rest)}. Point node {x} back at prev. Now prev = {show(done)}, cur = {show(rest)}.")
    assert done == list(reversed(a))
    lesson("reversing a linked list", "reverse a linked|reverse linked|reversing a linked|linked list reversal", f"Reverse the list {show(list(a))}.", steps + [f"cur is null, so the answer is prev: {show(done)}."],
           "Save next before you overwrite the pointer, or the rest of the list is lost. O(n) time, O(1) space.")


def cycle(n=5, back=2):
    nxt = {i: i + 1 for i in range(1, n)} | {n: back}
    slow = fast = 1
    steps = ["Start: slow and fast are both at node 1."]
    while True:
        slow, fast = nxt[slow], nxt[nxt[fast]]
        steps.append(f"slow moves 1 step to {slow}, fast moves 2 steps to {fast}." + (" They meet, so there is a cycle." if slow == fast else ""))
        if slow == fast:
            break
    lesson("cycle detection in a linked list", "detect a cycle|detect cycle|cycle detection|cycle in a linked|floyd|fast and slow|slow and fast", f"Does the list 1 -> 2 -> 3 -> 4 -> 5 -> back to {back} contain a cycle?", steps,
           "Inside a cycle, fast gains one node per move, so it must meet slow. Without a cycle, fast reaches null. O(n) time, O(1) space.")


def parentheses(s="{[()]}("):
    stack, steps, pair = [], [], {")": "(", "]": "[", "}": "{"}
    for c in s:
        if c not in pair:
            stack.append(c)
            steps.append(f"'{c}' opens: push. Stack, bottom to top: {' '.join(stack)}")
        else:
            assert stack.pop() == pair[c]
            steps.append(f"'{c}' closes and matches the top '{pair[c]}': pop. Stack: {' '.join(stack) or 'empty'}")
    assert stack
    lesson("stacks (matching brackets)", "stack|valid parenthes|balanced parenthes|balanced bracket", f"Are the brackets in {s} balanced?", steps + ["The end is reached but the stack is not empty. Answer: no."],
           "The last bracket opened must be the first one closed, which is what a stack gives. Three ways to fail: wrong type, nothing to pop, "
           "or something left at the end. O(n) time, O(n) space.")


def merge_sort(a=(5, 2, 4, 1)):
    steps = []

    def sort(x):
        if len(x) < 2:
            return x
        m = len(x) // 2
        steps.append(f"Split {x} into {x[:m]} and {x[m:]}.")
        l, r = sort(x[:m]), sort(x[m:])
        steps.append(f"Merge {l} and {r} into {sorted(l + r)}.")
        return sorted(l + r)

    assert sort(list(a)) == sorted(a)
    lesson("merge sort", "merge sort|mergesort|merge-sort", f"Sort {list(a)}.", steps,
           "Split until one element is left, then merge sorted halves by always taking the smaller front element. "
           "log n levels with n work each: O(n log n) time in every case, O(n) space, and stable.")


def bfs():
    graph = {"A": "BC", "B": "D", "C": "D", "D": "E", "E": ""}
    dist, queue, steps = {"A": 0}, deque("A"), ["Start: queue [A], distance of A is 0."]
    while queue:
        u = queue.popleft()
        new = [v for v in graph[u] if v not in dist]
        for v in new:
            dist[v] = dist[u] + 1
            queue.append(v)
        steps.append(f"Take {u}. " + (f"New: {', '.join(f'{v} at distance {dist[v]}' for v in new)}. " if new else "Nothing new. ")
                     + f"Queue [{', '.join(queue)}].")
    assert dist == {"A": 0, "B": 1, "C": 1, "D": 2, "E": 3}
    lesson("breadth-first search", "bfs|breadth first|breadth-first", "Find the distance from A to every node. Edges: A->B, A->C, B->D, C->D, D->E.", steps,
           "A queue visits nodes in order of distance, so the first time a node is reached is the shortest way when all edges cost the same. "
           "Mark a node when you add it, not when you take it. O(V + E) time, O(V) space.")


def coins(coins=(1, 3, 4), amount=6):
    dp, steps = [0], ["dp[0] = 0: no coins make 0."]
    for x in range(1, amount + 1):
        options = [(dp[x - c] + 1, c) for c in coins if c <= x]
        dp.append(min(options)[0])
        steps.append(f"dp[{x}] = min({', '.join(f'dp[{x - c}] + 1 = {v}' for v, c in options)}) = {dp[x]}.")
    greedy, rest = 0, amount
    for c in sorted(coins, reverse=True):
        greedy, rest = greedy + rest // c, rest % c
    assert (dp[amount], greedy) == (2, 3)
    lesson("dynamic programming (coin change)", "dynamic programming|coin change|tabulation|memoization|memoisation",
           f"What is the smallest number of coins from {list(coins)} that make {amount}?", steps + [f"Answer: {dp[amount]} (3 + 3)."],
           f"Solve small amounts first and reuse them: dp[x] = min(dp[x - coin] + 1). Always taking the largest coin gives {greedy} coins here, so greedy "
           "is wrong. O(amount x coins) time, O(amount) space.")


# The first match wins, so the more exact topics come first.
for make in (fixed_window, variable_window, prefix_sum, kadane, two_sum, two_pointers, binary_search, cycle, reverse_list,
             parentheses, merge_sort, bfs, coins):
    make()

out = ["// Written by tools/make_lessons.py, which runs each algorithm. Do not edit by hand."]
for name, keywords, problem, steps, idea in LESSONS:
    text = f"Problem: {problem}\n" + "".join(f"{i}. {s}\n" for i, s in enumerate(steps, 1)) + f"Key idea: {idea}\nExercise: {EXERCISE[name]}"
    out.append(f'{{"{name}", "{keywords}", "{NOT[name]}",\nR"LESSON({text})LESSON"}},')
path = Path(__file__).resolve().parent.parent / "src/lessons.inc"
path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print(f"{len(LESSONS)} lessons, longest {max(len(o) for o in out)} characters")
