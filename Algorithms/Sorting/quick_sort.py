# Algorithms/Sorting/quick_sort.py

def partition(arr, low, high):
    """
    This function takes the last element as the pivot, places the pivot
    element at its correct position in sorted array, and places all smaller 
    elements to the left of the pivot and all greater elements to the right.
    """
    # Choose the rightmost element as the pivot
    pivot = arr[high]
    i = low - 1

    # Traverse through all elements from low to high-1
    for j in range(low, high):
        if arr[j] <= pivot:
            i = i + 1
            arr[i], arr[j] = arr[j], arr[i]

    # Swap the pivot element (at arr[high]) with the element at i + 1
    # This places the pivot in its final, correct sorted position
    arr[i + 1], arr[high] = arr[high], arr[i + 1]

    # Return the index of the pivot element
    return i + 1

def quick_sort(arr, low=0, high=None):
    """
    The main function that implements QuickSort, using the partition function.
    """
    if high is None:
        high = len(arr) - 1

    if low < high:
        pi = partition(arr, low, high)

        quick_sort(arr, low, pi - 1)
        quick_sort(arr, pi + 1, high)

    return arr

# ----------------------------------------------------------------------
# Use Case and Test Block
# ----------------------------------------------------------------------

if __name__ == '__main__':
    # --- Use Case ---
    # Quick Sort is perfect for large, unorganized datasets, such as raw sensor 
    # data, financial transaction lists, or a collection of scores.
    # It provides fast average-case performance for in-memory sorting.

    print("--- Quick Sort Implementation Test ---")

    # 1. Test Case 1: Standard Unsorted Array
    test_array_1 = [10, 7, 8, 9, 1, 5]
    print(f"\nOriginal Array 1: {test_array_1}")
    sorted_array_1 = quick_sort(test_array_1.copy()) # Use .copy() to preserve original
    print(f"Sorted Array 1:   {sorted_array_1}")
    assert sorted_array_1 == [1, 5, 7, 8, 9, 10], "Test Case 1 Failed!"

    # 2. Test Case 2: Array with Duplicates
    test_array_2 = [3, 4, 2, 1, 4, 3, 2, 1]
    print(f"\nOriginal Array 2: {test_array_2}")
    sorted_array_2 = quick_sort(test_array_2.copy())
    print(f"Sorted Array 2:   {sorted_array_2}")
    assert sorted_array_2 == [1, 1, 2, 2, 3, 3, 4, 4], "Test Case 2 Failed!"

    # 3. Test Case 3: Already Sorted Array (Worst-Case for simple pivot)
    test_array_3 = [1, 2, 3, 4, 5]
    print(f"\nOriginal Array 3: {test_array_3}")
    sorted_array_3 = quick_sort(test_array_3.copy())
    print(f"Sorted Array 3:   {sorted_array_3}")
    assert sorted_array_3 == [1, 2, 3, 4, 5], "Test Case 3 Failed!"

    print("\nAll Quick Sort tests passed successfully!")