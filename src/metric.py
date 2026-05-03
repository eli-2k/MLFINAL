import numpy as np

# MAP@3 score function

def map_at_3(y_true, y_pred_top3):
    # total score across all rows
    total_score = 0

    # go through each and preds
    # y_true = correct fertilizer for each row
    # y_pred_top3 = top three predicted fertilizers for each row
    for actual, predictions in zip(y_true, y_pred_top3):

        # 0 pts starting
        row_score = 0

        # check first three
        for rank, predicted in enumerate(predictions):

            # give credit if correct
            if predicted == actual:
                row_score = 1 / (rank + 1)
                break

        # add row score to total score
        total_score += row_score

    # avg score
    return total_score / len(y_true)