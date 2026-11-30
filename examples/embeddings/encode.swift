import Foundation
import NaturalLanguage

let input = try JSONDecoder().decode(
    [String: String].self,
    from: FileHandle.standardInput.readDataToEndOfFile()
)

guard let model = NLEmbedding.sentenceEmbedding(
    for: .english,
    revision: 1
) else {
    fatalError("English sentence embedding revision 1 unavailable")
}

var vectors = [String: [Double]]()

for (id, text) in input where !text.isEmpty {
    guard let vector = model.vector(for: text) else {
        fatalError("Missing vector for \(id)")
    }

    let norm = sqrt(vector.reduce(0) { $0 + $1 * $1 })
    precondition(norm > 0 && vector.count == 512)

    vectors[id] = vector.map { $0 / norm }
}

let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
FileHandle.standardOutput.write(try encoder.encode(vectors))
