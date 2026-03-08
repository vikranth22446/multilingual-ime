"""Trie data structure for fast prefix lookups."""


class TrieNode:
    __slots__ = ("children", "values", "descendant_count")

    def __init__(self):
        self.children: dict[str, TrieNode] = {}
        self.values: list = []
        self.descendant_count: int = 0  # total values in this subtree


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, key: str, value):
        """Insert a key-value pair into the trie."""
        node = self.root
        node.descendant_count += 1
        for char in key:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
            node.descendant_count += 1
        node.values.append(value)

    def search_exact(self, key: str) -> list:
        """Return values for an exact key match."""
        node = self.root
        for char in key:
            if char not in node.children:
                return []
            node = node.children[char]
        return node.values

    def search_prefix(self, prefix: str, limit: int = 50) -> list:
        """Return all values whose keys start with the given prefix, up to limit."""
        node = self.root
        for char in prefix:
            if char not in node.children:
                return []
            node = node.children[char]

        results = []
        self._collect(node, results, limit)
        return results

    def count_prefix(self, prefix: str) -> int:
        """Count how many keys start with the given prefix. O(prefix_length)."""
        node = self.root
        for char in prefix:
            if char not in node.children:
                return 0
            node = node.children[char]
        return node.descendant_count

    def _collect(self, node: TrieNode, results: list, limit: int):
        """Recursively collect values from a subtree."""
        if len(results) >= limit:
            return
        results.extend(node.values[:limit - len(results)])
        for child in node.children.values():
            if len(results) >= limit:
                return
            self._collect(child, results, limit)
