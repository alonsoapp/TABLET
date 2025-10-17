import json

from google.protobuf.json_format import MessageToJson
from datasource.tapas.official_lib.protos import annotated_text_pb2


def convert_protobuf_to_json(protobuf_file, message_class):
  """Converts a protobuf file to JSON.

  Args:
    protobuf_file: Path to the protobuf file.
    message_class: The class representing the protobuf message type.

  Returns:
    A JSON string representing the protobuf data.
  """

  with open(protobuf_file, "rb") as f:
    message = message_class()
    message.ParseFromString(f.read())
  return MessageToJson(message)


# Example usage (assuming you have generated the message class from your .proto file)
# Replace "your_message_pb2.YourMessage" with the actual class name
json_data = convert_protobuf_to_json("data/tapas/interactions_sample.txtpb", annotated_text_pb2.Interaction())

# Print or write the JSON data
print(json_data)

# To write to a JSON file
with open("data.json", "w") as f:
  f.write(json_data)


"""
path = "data/tapas/interactions_sample.txtpb"
with open(path, "r", encoding="utf-8") as input_file:
  for line in input_file:
    interaction = text_format.Parse(line, interaction_pb2.Interaction())
    print(":D")
"""