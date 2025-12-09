# src/main.py
from src.data_loader import load_data
from src.similarity import compute_similarity
from src.recommender import predict_recommendations


def main():
    print("PHARMACY RECOMMENDER SYSTEM")
    print("=" * 50)

    # Load data
    matrix = load_data("data/pharmacy_data.csv")
    print(f"Loaded data for {matrix.shape[0]} users and {matrix.shape[1]} products\n")

    # Compute similarities
    print("Computing user similarities...")
    sim_df = compute_similarity(matrix)

    # Ask user who they want recommendations for
    while True:
        try:
            user_id = int(input("\nEnter user ID (1-5) or 0 to exit: "))
            if user_id == 0:
                print("Goodbye!")
                break
            if user_id not in matrix.index:
                print("User not found! Choose from 1 to 5.")
                continue

            print(f"\nGenerating recommendations for User {user_id}...")
            recs = predict_recommendations(matrix, sim_df, user_id, k=3, top_n=5)

            print(f"\nTop Recommendations for User {user_id}:")
            print("-" * 40)
            for rank, (item, score) in enumerate(recs, 1):
                print(f"{rank}. {item:<15} → Predicted rating: {score:.2f} ⭐")

        except ValueError:
            print("Please enter a valid number!")


if __name__ == "__main__":
    main()
