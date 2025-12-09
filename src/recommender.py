def predict_recommendations(user_item_matrix, user_sim_df, user_id, k=3, top_n=3):
    """Predict ratings and recommend top-N items for a user."""
    # Get top-k similar users (exclude self)
    similar_users = (
        user_sim_df.loc[user_id].sort_values(ascending=False)[1 : k + 1].index
    )
    user_ratings = user_item_matrix.loc[user_id]
    unseen_items = user_ratings[user_ratings == 0].index

    predictions = {}
    for item in unseen_items:
        num = den = 0
        for sim_user in similar_users:
            sim = user_sim_df.loc[user_id, sim_user]
            rating = user_item_matrix.loc[sim_user, item]
            if rating > 0:
                num += sim * rating
                den += sim
        if den > 0:
            predictions[item] = num / den
        else:
            predictions[item] = 0

    # Sort and return top-N
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return sorted_preds
