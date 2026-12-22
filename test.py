class Solution:
    def gcdOfStrings(self, str1: str, str2: str) -> str:

        if len(str1) < 1 or len(str2) > 1000:
            return "Please provide within range value!"

        k = min(len(str1), len(str2))

        while k > 0:
            if (len(str1) % k == 0) and (len(str2) % k == 0):
                print(f"Testing k={k} on {str1} and {str2}")
                x = str1[:k]
                if x * (len(str1) // k) == str1 and x * (len(str2) // k) == str2:
                    return x

            k -= 1

        return ""  # If no common brick works, return empty string
