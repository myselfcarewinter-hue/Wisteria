// Written by tools/make_lessons.py, which runs each algorithm. Do not edit by hand.
{"fixed-size sliding window", "fixed-size sliding|fixed size sliding|fixed sliding|fixed window", "variable|dynamic|substring|character|string|anagram",
R"LESSON(Problem: Find the maximum sum of 3 neighbours in [2, 1, 5, 1, 3, 2]. The window size is given: k = 3.
1. First window [2, 1, 5]: sum 8, best 8.
2. Add 1, remove 2: window [1, 5, 1], sum 7, best 8.
3. Add 3, remove 1: window [5, 1, 3], sum 9, best 9.
4. Add 2, remove 5: window [1, 3, 2], sum 6, best 9.
5. Answer: 9.
Key idea: Do not add up each window again: add the element that enters and subtract the one that leaves. O(n) time, O(1) space.
Exercise: Find the maximum sum of 4 neighbours in [4, 2, 1, 7, 8, 1, 2] without adding up any window from the beginning again.)LESSON"},
{"variable-size sliding window", "variable-size sliding|variable size sliding|variable sliding|dynamic sliding|sliding window", "fixed|maximum|substring|character|string|anagram",
R"LESSON(Problem: Find the minimum length of a contiguous subarray of [2, 3, 1, 2, 4, 3] whose sum is at least 7. The window size is NOT given.
1. right = 0: add 2. Window [2], sum 2. Below 7, so expand.
2. right = 1: add 3. Window [2, 3], sum 5. Below 7, so expand.
3. right = 2: add 1. Window [2, 3, 1], sum 6. Below 7, so expand.
4. right = 3: add 2. Window [2, 3, 1, 2], sum 8.
5. The sum was at least 7, so record length 4 (best 4) and shrink: remove 2. left = 1, window [3, 1, 2], sum 6.
6. right = 4: add 4. Window [3, 1, 2, 4], sum 10.
7. The sum was at least 7, so record length 4 (best 4) and shrink: remove 3. left = 2, window [1, 2, 4], sum 7.
8. The sum was at least 7, so record length 3 (best 3) and shrink: remove 1. left = 3, window [2, 4], sum 6.
9. right = 5: add 3. Window [2, 4, 3], sum 9.
10. The sum was at least 7, so record length 3 (best 3) and shrink: remove 2. left = 4, window [4, 3], sum 7.
11. The sum was at least 7, so record length 2 (best 2) and shrink: remove 4. left = 5, window [3], sum 3.
12. Answer: 2.
Key idea: Expand with right until the window is valid; while it is valid, record the answer and shrink with left. Each pointer only moves forward, so the time is O(n) and the space O(1). It needs numbers that are not negative.
Exercise: Find the minimum length of a contiguous subarray of [1, 4, 4, 2, 7] whose sum is at least 9. Write down left, right and the sum at every step.)LESSON"},
{"prefix sums", "prefix sum|prefix-sum|subarray sum equals", "2d|product|matrix|tree",
R"LESSON(Problem: Count the subarrays of [1, 2, 3, -3, 4] whose sum is exactly 3.
1. Start: prefix sum 0 was seen once.
2. x = 1: prefix 1. 1 - 3 = -2 was seen 0 time(s). Count 0.
3. x = 2: prefix 3. 3 - 3 = 0 was seen 1 time(s). Count 1.
4. x = 3: prefix 6. 6 - 3 = 3 was seen 1 time(s). Count 2.
5. x = -3: prefix 3. 3 - 3 = 0 was seen 1 time(s). Count 3.
6. x = 4: prefix 7. 7 - 3 = 4 was seen 0 time(s). Count 3.
7. Answer: 3.
Key idea: The sum of a subarray is the difference of two prefix sums, so look up prefix - k in a hash map of prefixes seen so far. O(n) time, O(n) space, and negative numbers are allowed.
Exercise: Count the subarrays of [1, 1, 1] whose sum is exactly 2. Write down the hash map after every element.)LESSON"},
{"Kadane's algorithm", "kadane|maximum subarray|max subarray|largest sum subarray", "product|circular|2d|length|minimum",
R"LESSON(Problem: Find the largest sum of a contiguous subarray of [-2, 1, -3, 4, -1, 2, 1, -5, 4].
1. Start: current -2, best -2.
2. x = 1: max(1, -2 + (1)) = 1. Best 1.
3. x = -3: max(-3, 1 + (-3)) = -2. Best 1.
4. x = 4: max(4, -2 + (4)) = 4. Best 4.
5. x = -1: max(-1, 4 + (-1)) = 3. Best 4.
6. x = 2: max(2, 3 + (2)) = 5. Best 5.
7. x = 1: max(1, 5 + (1)) = 6. Best 6.
8. x = -5: max(-5, 6 + (-5)) = 1. Best 6.
9. x = 4: max(4, 1 + (4)) = 5. Best 6.
10. Answer: 6.
Key idea: At each element, either extend the old subarray or start again here, whichever is larger. O(n) time, O(1) space.
Exercise: Every number in [-3, -1, -2] is negative. What must the answer be, and what goes wrong if you start with best = 0?)LESSON"},
{"hash map lookup (two sum)", "two sum|two-sum", "tree|bst|sorted",
R"LESSON(Problem: Find two numbers in [2, 7, 11, 15, 4] that add up to 15. The array is not sorted.
1. i = 0, x = 2: need 13, not in the map. Store 2 -> 0.
2. i = 1, x = 7: need 8, not in the map. Store 7 -> 1.
3. i = 2, x = 11: need 4, not in the map. Store 11 -> 2.
4. i = 3, x = 15: need 0, not in the map. Store 15 -> 3.
5. i = 4, x = 4: need 11, which is in the map at index 2. Answer: indices 2 and 4.
Key idea: Remember what you have seen, so the partner is found in O(1) on average. O(n) time, O(n) space. Look before you store, so an element is never paired with itself.
Exercise: Find two numbers in [3, 3, 4] that add up to 6. Why does it matter that you look before you store?)LESSON"},
{"two pointers", "two pointer|two-pointer", "three|3|palindrome|container|linked|fast",
R"LESSON(Problem: Find two numbers in the sorted array [1, 2, 4, 6, 10] that add up to 8.
1. left = 0 (1), right = 4 (10): sum 11, too large, so move right back.
2. left = 0 (1), right = 3 (6): sum 7, too small, so move left forward.
3. left = 1 (2), right = 3 (6): sum 8. Answer: indices 1 and 3.
Key idea: Because the array is sorted, a sum that is too small can only grow by moving left, and one that is too large can only fall by moving right. O(n) time, O(1) space.
Exercise: Find two numbers in the sorted array [1, 3, 5, 8, 11] that add up to 13. Write down both pointers at every step.)LESSON"},
{"binary search", "binary search|binary-search", "tree|bst|rotated|2d|matrix|answer|bound|occurrence",
R"LESSON(Problem: Find 11 in the sorted array [1, 3, 5, 7, 9, 11, 13].
1. low = 0, high = 6, mid = 3, value 7: smaller than 11, so low = 4.
2. low = 4, high = 6, mid = 5, value 11: found 11. Answer: index 5.
Key idea: The array must be sorted. Each comparison throws away half of what is left: O(log n) time, O(1) space. mid = low + (high - low) / 2 avoids overflow, and the loop runs while low <= high.
Exercise: Search for 4 in [1, 3, 5, 7, 9]. It is not there: at which values of low and high does the loop stop, and what do you return?)LESSON"},
{"cycle detection in a linked list", "detect a cycle|detect cycle|cycle detection|cycle in a linked|floyd|fast and slow|slow and fast", "directed|graph|remove|start|middle",
R"LESSON(Problem: Does the list 1 -> 2 -> 3 -> 4 -> 5 -> back to 2 contain a cycle?
1. Start: slow and fast are both at node 1.
2. slow moves 1 step to 2, fast moves 2 steps to 3.
3. slow moves 1 step to 3, fast moves 2 steps to 5.
4. slow moves 1 step to 4, fast moves 2 steps to 3.
5. slow moves 1 step to 5, fast moves 2 steps to 5. They meet, so there is a cycle.
Key idea: Inside a cycle, fast gains one node per move, so it must meet slow. Without a cycle, fast reaches null. O(n) time, O(1) space.
Exercise: Change the function so that it returns the node where the cycle begins.)LESSON"},
{"reversing a linked list", "reverse a linked|reverse linked|reversing a linked|linked list reversal", "group|doubly|recurs|between",
R"LESSON(Problem: Reverse the list 1 -> 2 -> 3 -> null.
1. Start: prev = null, cur = 1 -> 2 -> 3 -> null.
2. Save next = 2 -> 3 -> null. Point node 1 back at prev. Now prev = 1 -> null, cur = 2 -> 3 -> null.
3. Save next = 3 -> null. Point node 2 back at prev. Now prev = 2 -> 1 -> null, cur = 3 -> null.
4. Save next = null. Point node 3 back at prev. Now prev = 3 -> 2 -> 1 -> null, cur = null.
5. cur is null, so the answer is prev: 3 -> 2 -> 1 -> null.
Key idea: Save next before you overwrite the pointer, or the rest of the list is lost. O(n) time, O(1) space.
Exercise: Reverse 1 -> 2 -> 3 -> 4 -> null on paper, then write the function again without looking.)LESSON"},
{"stacks (matching brackets)", "stack|valid parenthes|balanced parenthes|balanced bracket", "queue|heap|overflow|full stack|full-stack|monotonic|min stack|memory|frame|call stack|longest|generate|implement",
R"LESSON(Problem: Are the brackets in {[()]}( balanced?
1. '{' opens: push. Stack, bottom to top: {
2. '[' opens: push. Stack, bottom to top: { [
3. '(' opens: push. Stack, bottom to top: { [ (
4. ')' closes and matches the top '(': pop. Stack: { [
5. ']' closes and matches the top '[': pop. Stack: {
6. '}' closes and matches the top '{': pop. Stack: empty
7. '(' opens: push. Stack, bottom to top: (
8. The end is reached but the stack is not empty. Answer: no.
Key idea: The last bracket opened must be the first one closed, which is what a stack gives. Three ways to fail: wrong type, nothing to pop, or something left at the end. O(n) time, O(n) space.
Exercise: What does the stack look like after each character of ([)], and at which character do you know the answer?)LESSON"},
{"merge sort", "merge sort|mergesort|merge-sort", "quick|linked|inversion|vs",
R"LESSON(Problem: Sort [5, 2, 4, 1].
1. Split [5, 2, 4, 1] into [5, 2] and [4, 1].
2. Split [5, 2] into [5] and [2].
3. Merge [5] and [2] into [2, 5].
4. Split [4, 1] into [4] and [1].
5. Merge [4] and [1] into [1, 4].
6. Merge [2, 5] and [1, 4] into [1, 2, 4, 5].
Key idea: Split until one element is left, then merge sorted halves by always taking the smaller front element. log n levels with n work each: O(n log n) time in every case, O(n) space, and stable.
Exercise: Merge [1, 4, 6] and [2, 3, 7] by hand. How many comparisons did you need?)LESSON"},
{"breadth-first search", "bfs|breadth first|breadth-first", "dfs|depth|tree|matrix|grid|island|maze|dijkstra",
R"LESSON(Problem: Find the distance from A to every node. Edges: A->B, A->C, B->D, C->D, D->E.
1. Start: queue [A], distance of A is 0.
2. Take A. New: B at distance 1, C at distance 1. Queue [B, C].
3. Take B. New: D at distance 2. Queue [C, D].
4. Take C. Nothing new. Queue [D].
5. Take D. New: E at distance 3. Queue [E].
6. Take E. Nothing new. Queue [].
Key idea: A queue visits nodes in order of distance, so the first time a node is reached is the shortest way when all edges cost the same. Mark a node when you add it, not when you take it. O(V + E) time, O(V) space.
Exercise: Change the function so that it returns the shortest path from A to E, not only its length.)LESSON"},
{"dynamic programming (coin change)", "dynamic programming|coin change|tabulation|memoization|memoisation", "knapsack|subsequence|fibonacci|stair|path|edit distance|matrix|robber|substring|ways",
R"LESSON(Problem: What is the smallest number of coins from [1, 3, 4] that make 6?
1. dp[0] = 0: no coins make 0.
2. dp[1] = min(dp[0] + 1 = 1) = 1.
3. dp[2] = min(dp[1] + 1 = 2) = 2.
4. dp[3] = min(dp[2] + 1 = 3, dp[0] + 1 = 1) = 1.
5. dp[4] = min(dp[3] + 1 = 2, dp[1] + 1 = 2, dp[0] + 1 = 1) = 1.
6. dp[5] = min(dp[4] + 1 = 2, dp[2] + 1 = 3, dp[1] + 1 = 2) = 2.
7. dp[6] = min(dp[5] + 1 = 3, dp[3] + 1 = 2, dp[2] + 1 = 3) = 2.
8. Answer: 2 (3 + 3).
Key idea: Solve small amounts first and reuse them: dp[x] = min(dp[x - coin] + 1). Always taking the largest coin gives 3 coins here, so greedy is wrong. O(amount x coins) time, O(amount) space.
Exercise: Coins [2, 5], amount 3. Fill in dp[0] to dp[3]. How do you show that an amount cannot be made?)LESSON"},
